"""Brain of a robot: turns the actions of brain_logic.py into goals for Nav2."""
import math
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from nav2_msgs.action import NavigateToPose
from nav2_msgs.action._navigate_to_pose import NavigateToPose_FeedbackMessage
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from escondite_interfaces.msg import GameState, RivalDetection, RobotMetrics
from escondite_ri import match_config
from escondite_ri.belief_logic import BeliefFilter
from escondite_ri.brain_logic import (DETECTION_AGE_S, STAY, Observation, QLearningBrain,
                                      create_brain, policy_field, should_replace_goal)
from escondite_ri.comun import actions
from escondite_ri.comun.grid import Grid
from escondite_ri.geometry import normalize_angle, yaw_from_quaternion
from escondite_ri.referee_logic import HIDING, SEARCHING
from escondite_ri.role_costmap_logic import to_occupancy_data

DEFAULT_DIFFUSION = 0.03
WATCH_ERROR = 0.5               # rad; with a 75 degree camera it already sees the target
ARROW_LENGTH = 0.65             # of the policy arrows, in cells
ARROW_WIDTH_M = 0.06
ARROW_HEIGHT_M = 0.05


class BrainNode(Node):
    '''
    Gathers what the robot knows, asks the brain for an action and sends the goal to Nav2.

    Attributes:
    ------------------
    robot: name of the robot (its namespace).
    role: 'seeker' (police) or 'hider' (thief).
    grid: decision grid of the map.
    brain_name: name of the brain in the configuration.
    brain: brain that chooses the actions.
    belief: belief about the position of the rival.
    state: last state of the match, or None.
    allies: {ally: cell}, with their real position.
    rivals: {rival: cell}, with their real position (only if knows_rivals).
    detections: {observer: (cell, instant)} of the last detection of each robot of the team.
    last_detection: last (cell, instant) of any of them, or None.
    new_detection: True if there has been a detection since the last decision.
    visits: number of decisions taken from each cell.
    goal_cell: cell of the current Nav2 goal, or None.
    goal_handle: handle of the last goal accepted by Nav2, or None.
    goal_time: instant at which the last goal was sent.
    distance_left: meters left to the current goal.
    goal_recoveries: Nav2 recoveries in the current goal.
    total_recoveries: Nav2 recoveries in the match.
    total_detections: detections received in the match.
    '''

    def __init__(self) -> None:
        '''
        Read the configuration, create the brain and connect the topics.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('brain_node')
        pkg = get_package_share_directory('escondite_ri')
        cfg = match_config.load_config(self.declare_parameter(
            'config', os.path.join(pkg, 'config', 'match.yaml')).value)
        self.robot = self.get_namespace().strip('/')
        self.role = match_config.role_of(self.robot)
        robot_cfg, decision = cfg['robots'][self.robot], cfg['decision']

        world = self.declare_parameter('world', cfg['scenario']['world']).value
        self.grid = Grid(os.path.join(pkg, 'maps', f'{world}.yaml'),
                         match_config.cell_size(cfg))
        self.belief = BeliefFilter(self.grid.obstacles)
        self.brain_name = robot_cfg['brain']
        epsilon = self.declare_parameter('epsilon', float(robot_cfg.get('epsilon', 0.0))).value
        self.brain = create_brain(self.brain_name, self.role, robot_cfg.get('rl_model', ''),
                                  epsilon)

        self.hider_moves = cfg['rules']['hider_moves']
        self.fov = math.radians(cfg['perception']['fov_deg'])
        self.max_range = float(cfg['perception']['max_range_m'])
        self.knows_rivals = robot_cfg.get('knows_rivals', decision.get('knows_rivals', False))
        self.diffusion = decision.get('belief_diffusion', DEFAULT_DIFFUSION)
        self.preemption_distance = self.declare_parameter(
            'preemption_distance_m', float(decision['preemption_distance_m'])).value
        rate = self.declare_parameter('rate_hz', float(decision['rate_hz'])).value
        # Off by default with RL, because it asks for the 9 values of every cell of the map
        self.show_policy = self.declare_parameter(
            'show_policy', not isinstance(self.brain, QLearningBrain)).value

        self.state = None
        self.allies = {}
        self.rivals = {}
        self.detections = {}
        self.last_detection = None
        self.new_detection = False
        self.visits = np.zeros(self.grid.shape, int)
        self.goal_cell = None
        self.goal_handle = None
        self.goal_time = -math.inf
        self.distance_left = math.inf
        self.goal_recoveries = 0
        self.total_recoveries = 0
        self.total_detections = 0

        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.pub_belief = self.create_publisher(OccupancyGrid, 'belief', 10)
        self.pub_utility = self.create_publisher(OccupancyGrid, 'utility', 10)
        self.pub_policy = self.create_publisher(MarkerArray, 'policy', 10)
        self.pub_metrics = self.create_publisher(RobotMetrics, 'metrics', 10)
        self._subscribe(cfg)
        self.create_timer(1.0 / rate, self._step)
        self.get_logger().info(f'{self.robot}: brain {self.brain_name} ready, '
                               f'knows_rivals={self.knows_rivals}, epsilon={epsilon}')

    def _subscribe(self, cfg: dict) -> None:
        '''
        Subscribe to the state of the match, to the team and, if they are known, to the rivals.

        Parameters:
        ------------------
        cfg: configuration of the match.

        Return:
        -----------
        None.
        '''
        self.create_subscription(GameState, '/game/state', self._on_state, 10)
        for name in cfg['robots']:
            ally = match_config.role_of(name) == self.role
            if ally:
                self.create_subscription(RivalDetection, f'/{name}/detections',
                                         lambda msg, n=name: self._on_detection(n, msg), 10)
            if name != self.robot and (ally or self.knows_rivals):
                cells = self.allies if ally else self.rivals
                self.create_subscription(
                    Odometry, f'/{name}/sim_ground_truth_pose',
                    lambda msg, n=name, c=cells: self._on_pose(n, c, msg),
                    qos_profile_sensor_data)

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

    # ---------- Inputs ----------

    def _on_state(self, msg: GameState) -> None:
        '''
        Store the state of the match.

        Parameters:
        ------------------
        msg: state published by the referee.

        Return:
        -----------
        None.
        '''
        self.state = msg

    def _on_pose(self, name: str, cells: dict, msg: Odometry) -> None:
        '''
        Store the cell of another robot.

        Parameters:
        ------------------
        name: name of the robot.
        cells: dictionary to store it in (allies or rivals).
        msg: pose of the robot in Gazebo.

        Return:
        -----------
        None.
        '''
        p = msg.pose.pose.position
        cells[name] = self.grid.world_to_cell(p.x, p.y)

    def _on_detection(self, observer: str, msg: RivalDetection) -> None:
        '''
        Store a detection of the team.

        Parameters:
        ------------------
        observer: robot that has seen the rival.
        msg: detection.

        Return:
        -----------
        None.
        '''
        self.last_detection = (self.grid.world_to_cell(msg.x, msg.y), self._now())
        self.detections[observer] = self.last_detection
        self.new_detection = True
        self.total_detections += 1

    def _pose(self) -> tuple[float, float, float] | None:
        '''
        Pose of the robot in the map, from its localization.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        (x, y, yaw) in meters and radians, or None if it is not localized yet.
        '''
        try:
            tf = self.buffer.lookup_transform('map', 'base_link', Time()).transform
        except TransformException:
            return None
        q = tf.rotation
        return tf.translation.x, tf.translation.y, yaw_from_quaternion(q.x, q.y, q.z, q.w)

    # ---------- Decision ----------

    def _can_move(self) -> bool:
        '''
        Check if the rules let the robot move now.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        True if it can move.
        '''
        if self.state is None or self.robot in self.state.captured:
            return False
        if self.role == 'seeker':
            return self.state.phase == SEARCHING
        return self.state.phase == HIDING or (self.state.phase == SEARCHING
                                              and self.hider_moves)

    def _observe(self, cell: tuple[int, int]) -> Observation:
        '''
        Gather what the robot knows.

        Parameters:
        ------------------
        cell: (row, column) of the robot.

        Return:
        -----------
        Observation for the brain.
        '''
        captured = self.state.captured
        if self.knows_rivals:
            rivals = [c for name, c in self.rivals.items() if name not in captured]
        else:
            rivals = self._recent_detections()
        last_cell, last_time = self.last_detection or (None, -math.inf)
        return Observation(
            cell, self.grid.obstacles, self.visits,
            allies=[c for name, c in self.allies.items() if name not in captured],
            rivals=rivals, last_detection=last_cell, detection_age=self._now() - last_time,
            belief=self.belief.belief)

    def _recent_detections(self) -> list[tuple[int, int]]:
        '''
        Cells where the team has detected a rival a short time ago.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        List of cells.
        '''
        return [cell for cell, instant in self.detections.values()
                if self._now() - instant <= DETECTION_AGE_S]

    def _step(self) -> None:
        '''
        Decision cycle: update the belief, choose an action and move.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        pose = self._pose()
        if pose is not None and self.state is not None and self.state.phase == SEARCHING:
            self._update_belief(pose)
        self._publish_metrics()
        if pose is None or not self._can_move():
            self._cancel_goal()
            return

        cell = self.grid.world_to_cell(pose[0], pose[1])
        self.visits[cell] += 1
        obs = self._observe(cell)
        action = self.brain.decide(obs)
        self._publish_views(obs)
        if action == STAY:
            self._stay(cell, pose)
        else:
            self._go_to(actions.apply_action(cell, action, self.grid.obstacles), pose)
        self.new_detection = False

    def _update_belief(self, pose: tuple[float, float, float]) -> None:
        '''
        Update the belief with the last image.

        Parameters:
        ------------------
        pose: (x, y, yaw) of the robot.

        Return:
        -----------
        None.
        '''
        if self.hider_moves:
            self.belief.predict(self.diffusion)
        self.belief.update(self.grid.world_to_cell(pose[0], pose[1]), pose[2],
                           self._recent_detections() if self.new_detection else [],
                           self.grid.cell_size, self.fov, self.max_range)

    # ---------- Movement ----------

    def _go_to(self, cell: tuple[int, int], pose: tuple[float, float, float]) -> None:
        '''
        Send the robot to a cell, if it is time to replace the current goal.

        Parameters:
        ------------------
        cell: (row, column) to go to.
        pose: (x, y, yaw) of the robot.

        Return:
        -----------
        None.
        '''
        if should_replace_goal(self.goal_cell, cell, self.distance_left,
                               self.preemption_distance, self.new_detection,
                               self._now() - self.goal_time):
            x, y = self.grid.cell_to_world(*cell)
            self._send_goal(cell, math.atan2(y - pose[1], x - pose[0]))

    def _stay(self, cell: tuple[int, int], pose: tuple[float, float, float]) -> None:
        '''
        Keep the robot still. During the search, a thief turns towards the last detection, or
        to the center of the arena: it reaches its hiding place looking at the wall, so it
        would not see the police coming.

        Parameters:
        ------------------
        cell: (row, column) of the robot.
        pose: (x, y, yaw) of the robot.

        Return:
        -----------
        None.
        '''
        if self.role == 'hider' and self.state.phase == SEARCHING:
            rows, cols = self.grid.shape
            watched = self.last_detection[0] if self.last_detection else (rows // 2, cols // 2)
            x, y = self.grid.cell_to_world(*watched)
            yaw = math.atan2(y - pose[1], x - pose[0])
            if abs(normalize_angle(yaw - pose[2])) > WATCH_ERROR:
                if self.goal_cell != cell:
                    self._cancel_goal()
                    self._send_goal(cell, yaw)
                return
        self._cancel_goal()

    def _send_goal(self, cell: tuple[int, int], yaw: float) -> None:
        '''
        Send a goal to Nav2.

        Parameters:
        ------------------
        cell: (row, column) to go to.
        yaw: final orientation in radians.

        Return:
        -----------
        None.
        '''
        if not self.nav_client.server_is_ready():
            return
        goal = NavigateToPose.Goal()
        goal.pose.header = self._map_header()
        goal.pose.pose = self._flat_pose(cell, yaw)
        self.goal_cell = cell
        self.goal_time = self._now()
        self.distance_left = math.inf
        self.goal_recoveries = 0
        future = self.nav_client.send_goal_async(goal, feedback_callback=self._on_feedback)
        future.add_done_callback(self._on_goal_response)

    def _cancel_goal(self) -> None:
        '''
        Cancel the current goal, if there is one.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        if self.goal_handle is not None and self.goal_cell is not None:
            self.goal_handle.cancel_goal_async()
        self.goal_cell = None

    def _on_goal_response(self, future: Future) -> None:
        '''
        Store the goal if Nav2 accepts it.

        Parameters:
        ------------------
        future: answer of Nav2.

        Return:
        -----------
        None.
        '''
        handle = future.result()
        if not handle.accepted:
            self.goal_cell = None
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self._on_goal_done)

    def _on_goal_done(self, _: Future) -> None:
        '''
        Forget the goal when it ends, so that the next decision can send another one.

        Parameters:
        ------------------
        _: result of the goal (not used).

        Return:
        -----------
        None.
        '''
        self.goal_cell = None

    def _on_feedback(self, msg: NavigateToPose_FeedbackMessage) -> None:
        '''
        Store the distance left and count the recoveries of Nav2.

        Parameters:
        ------------------
        msg: progress of the goal.

        Return:
        -----------
        None.
        '''
        self.distance_left = msg.feedback.distance_remaining
        recoveries = msg.feedback.number_of_recoveries
        self.total_recoveries += max(0, recoveries - self.goal_recoveries)
        self.goal_recoveries = max(recoveries, self.goal_recoveries)

    # ---------- Outputs ----------

    def _map_header(self) -> Header:
        '''
        Header of a message in the map frame.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Header with the current time.
        '''
        return Header(frame_id='map', stamp=self.get_clock().now().to_msg())

    def _flat_pose(self, cell: tuple[int, int], yaw: float) -> Pose:
        '''
        Pose in the center of a cell.

        Parameters:
        ------------------
        cell: (row, column).
        yaw: orientation in radians.

        Return:
        -----------
        Pose on the floor.
        '''
        pose = Pose()
        pose.position.x, pose.position.y = self.grid.cell_to_world(*cell)
        pose.orientation.z = math.sin(yaw / 2.0)
        pose.orientation.w = math.cos(yaw / 2.0)
        return pose

    def _publish_views(self, obs: Observation) -> None:
        '''
        Publish the belief, the utility and the policy, to see them in RViz2.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        None.
        '''
        self._publish_matrix(self.pub_belief, obs.belief, 0.0, obs.belief.max())
        field = policy_field(self.brain, obs) if self.show_policy else None
        if field is not None:
            utility, policy = field
            values = utility[self.grid.obstacles == 0]
            self._publish_matrix(self.pub_utility, utility, values.min(), values.max())
            self._publish_policy(policy)

    def _publish_matrix(self, pub: Publisher, matrix: np.ndarray, low: float,
                        high: float) -> None:
        '''
        Publish a matrix of the grid as an OccupancyGrid.

        Parameters:
        ------------------
        pub: publisher to use.
        matrix: one value per cell.
        low: value shown as 0.
        high: value shown as 100.

        Return:
        -----------
        None.
        '''
        msg = OccupancyGrid(header=self._map_header())
        rows, cols = matrix.shape
        msg.info.resolution = self.grid.cell_size
        msg.info.width, msg.info.height = cols, rows
        msg.info.origin.position.x = self.grid.x_min
        msg.info.origin.position.y = self.grid.y_max - rows * self.grid.cell_size
        scaled = (matrix - low) / (high - low) if high > low else np.zeros_like(matrix)
        scaled[self.grid.obstacles != 0] = 0.0
        msg.data = to_occupancy_data(np.rint(np.clip(scaled, 0.0, 1.0) * 100).astype(np.int8))
        pub.publish(msg)

    def _publish_policy(self, policy: np.ndarray) -> None:
        '''
        Publish an arrow with the action of each cell.

        Parameters:
        ------------------
        policy: action (0 to 8) of each cell.

        Return:
        -----------
        None.
        '''
        arrows = MarkerArray()
        header = self._map_header()
        for i, (cell, action) in enumerate(np.ndenumerate(policy)):
            arrow = Marker(header=header, ns='policy', id=i, type=Marker.ARROW,
                           action=Marker.ADD if action != STAY else Marker.DELETE)
            if action != STAY:
                dr, dc = actions.MOVES[action]
                arrow.pose = self._flat_pose(cell, math.atan2(-dr, dc))    # row 0 is the top
                arrow.pose.position.z = ARROW_HEIGHT_M
                arrow.scale.x = ARROW_LENGTH * self.grid.cell_size
                arrow.scale.y = arrow.scale.z = ARROW_WIDTH_M
                name = 'blue' if self.role == 'seeker' else 'red'
                (arrow.color.r, arrow.color.g, arrow.color.b,
                 arrow.color.a) = match_config.COLORS[name]
            arrows.markers.append(arrow)
        self.pub_policy.publish(arrows)

    def _publish_metrics(self) -> None:
        '''
        Publish the metrics of the robot, which the referee saves.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        visited = int(np.count_nonzero(self.visits))
        self.pub_metrics.publish(RobotMetrics(
            stamp=self.get_clock().now().to_msg(), robot=self.robot, role=self.role,
            brain=self.brain_name, visited_cells=visited,
            total_free_cells=self.belief.n_free,
            coverage_pct=100.0 * visited / self.belief.n_free,
            nav2_recoveries=self.total_recoveries, total_detections=self.total_detections,
            entropy=self.belief.entropy()))


def main() -> None:
    '''
    Run the node until it is stopped.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    rclpy.init()
    node = BrainNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
