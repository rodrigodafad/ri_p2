"""Activates the ros2_control controllers of a simulated Create 3, instead of the 'spawner'
of controller_manager.

All the spawners of the computer share a lock file. With two robots, a call that got stuck
kept the lock and the other robot was left without controllers, so without odometry nor Nav2.
This node uses no lock, limits the time of each call and checks the state again if an answer
is lost. If several in a row are lost, the DDS connection is broken and rclpy is restarted.

It ends with code 0 when the controllers are active, or 1 if the deadline passes.
"""
import time

import rclpy
from controller_manager_msgs.srv import (ConfigureController, ListControllers,
                                         LoadController, SwitchController)
from rclpy.node import Node

CONTROLLERS = ['joint_state_broadcaster', 'diffdrive_controller']   # in this order
CALL_TIMEOUT_S = 10.0          # real time to wait for each answer
SWITCH_TIMEOUT_S = 5           # time controller_manager has to activate a controller
STEP_PERIOD_S = 0.5            # pause between two steps
FAILURES_TO_RECONNECT = 2      # queries in a row without answer before reconnecting


class ControllersNode(Node):
    '''
    Loads, configures and activates the controllers of a robot.

    Attributes:
    ------------------
    deadline: maximum time to activate them, in seconds.
    service_clients: clients of the controller_manager services.
    '''

    def __init__(self) -> None:
        '''
        Read the parameters and create the service clients.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('controllers')
        self.deadline = self.declare_parameter('deadline_s', 300.0).value
        services = {'list_controllers': ListControllers, 'load_controller': LoadController,
                    'configure_controller': ConfigureController,
                    'switch_controller': SwitchController}
        self.service_clients = {
            name: self.create_client(kind, f'controller_manager/{name}')
            for name, kind in services.items()
        }

    def _call(self, service: str, request: object) -> object | None:
        '''
        Call a service of controller_manager and wait for the answer.

        Parameters:
        ------------------
        service: name of the service.
        request: request to send.

        Return:
        -----------
        Answer of the service, or None if it does not arrive in time.
        '''
        client = self.service_clients[service]
        if not client.wait_for_service(timeout_sec=CALL_TIMEOUT_S):
            return None
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=CALL_TIMEOUT_S)
        if not future.done():
            self.get_logger().warn(f'{service}: no answer in {CALL_TIMEOUT_S:.0f} s')
            client.remove_pending_request(future)
            return None
        return future.result()

    def _states(self) -> dict[str, str] | None:
        '''
        State of the controllers that are loaded.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        {controller: state}, or None if controller_manager does not answer.
        '''
        answer = self._call('list_controllers', ListControllers.Request())
        return None if answer is None else {c.name: c.state for c in answer.controller}

    def _step(self, name: str, state: str | None) -> None:
        '''
        Take a controller one step closer to active.

        Parameters:
        ------------------
        name: name of the controller.
        state: its current state, or None if it is not loaded.

        Return:
        -----------
        None.
        '''
        if state is None:
            self._call('load_controller', LoadController.Request(name=name))
        elif state == 'unconfigured':
            self._call('configure_controller', ConfigureController.Request(name=name))
        elif state == 'inactive':
            request = SwitchController.Request(activate_controllers=[name],
                                               strictness=SwitchController.Request.STRICT,
                                               activate_asap=True)
            request.timeout.sec = SWITCH_TIMEOUT_S
            self._call('switch_controller', request)

    def activate(self, end: float) -> bool | None:
        '''
        Activate the controllers, one step at a time.

        Parameters:
        ------------------
        end: instant of time.monotonic() at which it gives up.

        Return:
        -----------
        True if they are active, False if the time is over, None if it has to reconnect.
        '''
        failures = 0
        while rclpy.ok() and time.monotonic() < end:
            states = self._states()
            if states is None:
                failures += 1
                self.get_logger().info('Waiting for controller_manager...')
                if failures >= FAILURES_TO_RECONNECT:
                    return None
                continue
            failures = 0
            pending = next((c for c in CONTROLLERS if states.get(c) != 'active'), None)
            if pending is None:
                self.get_logger().info('Active controllers: ' + ', '.join(CONTROLLERS))
                return True
            self._step(pending, states.get(pending))
            time.sleep(STEP_PERIOD_S)
        self.get_logger().error(f'Controllers not active after {self.deadline:.0f} s')
        return False


def main() -> None:
    '''
    Activate the controllers, reconnecting as many times as needed, and end.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    start = time.monotonic()
    done = None
    while done is None:
        rclpy.init()
        node = ControllersNode()
        try:
            done = node.activate(start + node.deadline)
            if done is None:
                node.get_logger().warn('No answer from controller_manager: reconnecting')
        except KeyboardInterrupt:
            done = False
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    raise SystemExit(0 if done else 1)


if __name__ == '__main__':
    main()
