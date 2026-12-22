"""Referee of a full match: reads the real poses, applies the rules and publishes /game/state."""
import os
import time

import rclpy
from ament_index_python.packages import get_package_share_directory
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from escondite_interfaces.msg import GameState, RobotMetrics
from escondite_ri import match_config
from escondite_ri.comun.grid import Grid
from escondite_ri.referee_logic import PHASE_NAMES, WAITING, Referee, brain_names, save_match

PERIOD_S = 0.1               # time between two checks of the rules
NAV2_RETRY_S = 2.0           # time between two queries to the Nav2 of a robot
NAV2_NOTICE_S = 10.0         # time between two messages while waiting for Nav2


def state_msg(referee: Referee) -> GameState:
    '''
    State of a match as a ROS message.

    Parameters:
    ------------------
    referee: referee of the match.

    Return:
    -----------
    Message for /game/state.
    '''
    msg = GameState()
    msg.phase = referee.phase
    msg.phase_time_left = referee.phase_time_left
    msg.total_time = referee.total_time
    msg.min_distance = referee.min_distance()
    msg.n_seekers = len(referee.seekers)
    msg.n_free_hiders = len(referee.free_hiders)
    msg.captured = list(referee.capture_times)
    return msg


def metrics_dict(msg: RobotMetrics) -> dict:
    '''
    Metrics of a robot as a dictionary that can be saved in JSON.

    Parameters:
    ------------------
    msg: message sent by the brain of the robot.

    Return:
    -----------
    Dictionary with the metrics.
    '''
    return {
        'role': msg.role,
        'brain': msg.brain,
        'visited_cells': msg.visited_cells,
        'total_free_cells': msg.total_free_cells,
        'coverage_pct': round(msg.coverage_pct, 2),
        'nav2_recoveries': msg.nav2_recoveries,
        'total_detections': msg.total_detections,
        'entropy': round(msg.entropy, 4),
    }


class RefereeNode(Node):
    '''
    Connects the rules of the match with the topics of the robots.

    Attributes:
    ------------------
    referee: state machine with the rules.
    extra: data of the match that is saved with the metrics.
    results_dir: folder of the results ('' = do not save them).
    exit_when_done: True to close the node when the match ends.
    nav2_clients: client of the Nav2 state of each robot that is not active yet.
    nav2_queries: {robot: (future, instant)} of the last query to its Nav2.
    last_time: instant of the last check of the rules.
    last_notice: instant of the last message about Nav2.
    saved: True when the result of the match has been saved.
    '''

    def __init__(self) -> None:
        '''
        Read the configuration and connect the topics.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('referee_node')
        pkg = get_package_share_directory('escondite_ri')
        cfg = match_config.load_config(self.declare_parameter(
            'config', os.path.join(pkg, 'config', 'match.yaml')).value)
        world = self.declare_parameter('world', cfg['scenario']['world']).value
        localization = self.declare_parameter('localization', cfg['localization']['mode']).value
        self.results_dir = self.declare_parameter('results_dir', '').value
        self.exit_when_done = self.declare_parameter('exit_when_done', False).value

        rules = cfg['rules']
        to_cell = None
        if rules['capture_mode'] == 'grid':
            to_cell = Grid(os.path.join(pkg, 'maps', f'{world}.yaml'),
                           match_config.cell_size(cfg)).world_to_cell
        self.referee = Referee(
            match_config.team(cfg, 'seeker'), match_config.team(cfg, 'hider'),
            rules['initial_wait'], rules['hiding_time'], rules['time_limit'],
            rules['capture_radius_m'], to_cell, rules['capture_radius_cells'])
        self.extra = {'sim_mode': 'tb4', 'world': world, 'localization': localization,
                      **brain_names(cfg)}

        self.pub = self.create_publisher(GameState, '/game/state', 10)
        self.nav2_clients = {}
        self.nav2_queries = {}
        for robot in cfg['robots']:
            self.create_subscription(Odometry, f'/{robot}/sim_ground_truth_pose',
                                     lambda msg, r=robot: self._on_pose(r, msg),
                                     qos_profile_sensor_data)
            self.create_subscription(RobotMetrics, f'/{robot}/metrics',
                                     lambda msg, r=robot: self._on_metrics(r, msg), 10)
            # bt_navigator is the last one to be active. Its action server is not enough: Nav2
            # creates it before, and a robot without odometry stays there without moving
            self.nav2_clients[robot] = self.create_client(
                GetState, f'/{robot}/bt_navigator/get_state')

        self.last_time = self._now()
        self.last_notice = None
        self.saved = False
        self.create_timer(PERIOD_S, self._step)
        self.get_logger().info(f'Referee ready: {self.referee.seekers} vs {self.referee.hiders}')

    def _now(self) -> float:
        '''
        Current time of the simulation.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Seconds.
        '''
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_pose(self, robot: str, msg: Odometry) -> None:
        '''
        Send the real position of a robot to the referee.

        Parameters:
        ------------------
        robot: name of the robot.
        msg: pose of the robot in Gazebo.

        Return:
        -----------
        None.
        '''
        self.referee.update_pose(robot, msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _on_metrics(self, robot: str, msg: RobotMetrics) -> None:
        '''
        Send the metrics of a robot to the referee.

        Parameters:
        ------------------
        robot: name of the robot.
        msg: metrics sent by its brain.

        Return:
        -----------
        None.
        '''
        self.referee.update_metrics(robot, metrics_dict(msg))

    def _nav2_ready(self) -> bool:
        '''
        Check, without blocking, if Nav2 is active in all the robots. The match waits for it:
        otherwise the robot that takes longer to start would lose its time to hide.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        True if all of them are active.
        '''
        for robot, client in list(self.nav2_clients.items()):
            future, asked = self.nav2_queries.get(robot, (None, -NAV2_RETRY_S))
            if future is not None and future.done():
                answer = future.result()
                if answer is not None and answer.current_state.id == State.PRIMARY_STATE_ACTIVE:
                    del self.nav2_clients[robot]
                    continue
            if time.monotonic() - asked >= NAV2_RETRY_S and client.service_is_ready():
                if future is not None and not future.done():
                    client.remove_pending_request(future)      # the answer was lost
                self.nav2_queries[robot] = (client.call_async(GetState.Request()),
                                            time.monotonic())
        return not self.nav2_clients

    def _step(self) -> None:
        '''
        Advance the match, publish its state and save the result when it ends.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        now = self._now()
        dt = max(0.0, now - self.last_time)
        self.last_time = now

        if self.referee.phase == WAITING and not self._nav2_ready():
            if self.last_notice is None or now - self.last_notice > NAV2_NOTICE_S:
                self.last_notice = now
                self.get_logger().info(f'Waiting for Nav2 of: {", ".join(self.nav2_clients)}')
        else:
            phase, caught = self.referee.phase, len(self.referee.capture_times)
            self.referee.update(dt)
            for hider in list(self.referee.capture_times)[caught:]:
                self.get_logger().info(f'{hider} caught')
            if self.referee.phase != phase:
                self.get_logger().info(f'Phase: {PHASE_NAMES[self.referee.phase]}')
        self.pub.publish(state_msg(self.referee))
        if self.referee.finished and not self.saved:
            self._finish()

    def _finish(self) -> None:
        '''
        Show and save the result, and close the node if it was asked to.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        self.saved = True
        summary = self.referee.summary(self.extra)
        self.get_logger().info(f'End of the match: winner={summary["winner"]}, '
                               f'search_time={summary["search_time_s"]} s')
        if self.results_dir:
            path = save_match(self.results_dir, summary)
            self.get_logger().info(f'Metrics saved in {path}')
        if self.exit_when_done:
            self.create_timer(1.0, rclpy.try_shutdown)


def main() -> None:
    '''
    Run the node until it is stopped or the match ends.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    rclpy.init()
    node = RefereeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
