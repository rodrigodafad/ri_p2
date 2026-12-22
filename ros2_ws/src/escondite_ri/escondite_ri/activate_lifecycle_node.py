"""Takes the Nav2 lifecycle nodes (localization and navigation) to 'active', with retries.

It replaces nav2_lifecycle_manager, which asks for each transition only once: if the answer
is lost (it happens when the computer is loaded), it waits forever and that robot is left
without map or navigation. This node asks for the real state and repeats the transition that
is missing. It ends when all of them are active, because staying alive would only waste CPU.
"""
import time

import rclpy
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.client import Client
from rclpy.node import Node

NEXT_TRANSITION = {   # current state -> transition that takes it closer to active
    State.PRIMARY_STATE_UNCONFIGURED: Transition.TRANSITION_CONFIGURE,
    State.PRIMARY_STATE_INACTIVE: Transition.TRANSITION_ACTIVATE,
}


class ActivateLifecycleNode(Node):
    '''
    Configures and activates a list of lifecycle nodes.

    Attributes:
    ------------------
    names: nodes to activate, relative to the namespace.
    period: seconds between two checks of a node.
    timeout: seconds to wait for each answer.
    state_clients: (get_state, change_state) service clients of each node.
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
        super().__init__('activate_lifecycle')
        self.names = list(self.declare_parameter('node_names', ['map_server']).value)
        self.period = float(self.declare_parameter('period_s', 0.5).value)
        self.timeout = float(self.declare_parameter('timeout_s', 5.0).value)
        self.state_clients = {
            name: (self.create_client(GetState, f'{name}/get_state'),
                   self.create_client(ChangeState, f'{name}/change_state'))
            for name in self.names
        }

    def _call(self, client: Client,
              request: GetState.Request | ChangeState.Request
              ) -> GetState.Response | ChangeState.Response | None:
        '''
        Call a service and wait for the answer.

        Parameters:
        ------------------
        client: client of the service.
        request: request to send.

        Return:
        -----------
        Answer of the service, or None if it does not arrive in time.
        '''
        if not client.wait_for_service(timeout_sec=self.timeout):
            return None
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.timeout)
        return future.result() if future.done() else None

    def activate_all(self) -> None:
        '''
        Configure all the nodes, in order, and then activate them.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        for target in (State.PRIMARY_STATE_INACTIVE, State.PRIMARY_STATE_ACTIVE):
            for name in self.names:
                self._take_to(name, target)
        self.get_logger().info(f'Active: {", ".join(self.names)}')

    def _take_to(self, name: str, target: int) -> None:
        '''
        Repeat the missing transitions of a node until it reaches a state.

        Parameters:
        ------------------
        name: name of the node.
        target: state to reach (already being active also counts as inactive).

        Return:
        -----------
        None.
        '''
        get_client, change_client = self.state_clients[name]
        while rclpy.ok():
            answer = self._call(get_client, GetState.Request())
            if answer is None:
                self.get_logger().warn(f'{name}: no answer to get_state, trying again')
                continue
            state = answer.current_state.id
            if state in (target, State.PRIMARY_STATE_ACTIVE):
                return
            if state in NEXT_TRANSITION:      # otherwise it is in the middle of a transition
                request = ChangeState.Request()
                request.transition.id = NEXT_TRANSITION[state]
                self._call(change_client, request)   # if the answer is lost, get_state tells
            time.sleep(self.period)


def main() -> None:
    '''
    Activate the nodes and end.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    rclpy.init()
    node = ActivateLifecycleNode()
    try:
        node.activate_all()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
