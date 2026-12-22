"""Simple navigation of the fast mode (fast.launch.py), instead of Nav2.

It offers the same navigate_to_pose action as Nav2, so brain_node does not change. It drives
the robot in a straight line: the brain always asks for a free neighboring cell, so there is
nothing to plan or avoid. It also publishes map -> base_link with the real pose.
"""
import math
import time

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse
from rclpy.action.server import ServerGoalHandle
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from tf2_ros import TransformBroadcaster

from escondite_ri.geometry import normalize_angle, yaw_from_quaternion

CONTROL_PERIOD_S = 0.05
TURN_GAIN = 5.0         # (rad/s) per radian of error
SPEED_GAIN = 3.0        # (m/s) per meter left


class SimpleNavNode(Node):
    '''
    Takes the robot to the last goal received.

    Attributes:
    ------------------
    max_speed: maximum linear speed in m/s.
    max_turn: maximum angular speed in rad/s.
    tolerance: distance to the goal at which it counts as reached, in meters.
    pose: real (x, y, yaw) of the robot, or None.
    target: (x, y) to reach, or None if the robot is stopped.
    active_goal: last goal accepted; the previous ones are aborted.
    '''

    def __init__(self) -> None:
        '''
        Read the parameters, connect the topics and start the action server.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('simple_nav_node')
        self.max_speed = float(self.declare_parameter('speed', 1.0).value)
        self.max_turn = float(self.declare_parameter('turn_speed', 4.0).value)
        self.tolerance = float(self.declare_parameter('tolerance', 0.08).value)
        self.pose = None
        self.target = None
        self.active_goal = None

        group = ReentrantCallbackGroup()
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(Odometry, 'sim_ground_truth_pose', self._on_pose, 10,
                                 callback_group=group)
        ActionServer(self, NavigateToPose, 'navigate_to_pose', self._execute,
                     cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=group)
        self.create_timer(CONTROL_PERIOD_S, self._control, callback_group=group)

    def _on_pose(self, msg: Odometry) -> None:
        '''
        Store the real pose of the robot and publish it as map -> base_link.

        Parameters:
        ------------------
        msg: pose of the robot in Gazebo.

        Return:
        -----------
        None.
        '''
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (p.x, p.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))
        tf = TransformStamped()
        tf.header.stamp = msg.header.stamp
        tf.header.frame_id = 'map'
        tf.child_frame_id = 'base_link'
        tf.transform.translation.x = p.x
        tf.transform.translation.y = p.y
        tf.transform.rotation = q
        self.broadcaster.sendTransform(tf)

    def _control(self) -> None:
        '''
        Proportional control: turn towards the target and go faster the better it is aligned.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        cmd = Twist()
        target = self.target
        if self.pose is not None and target is not None:
            x, y, yaw = self.pose
            dx, dy = target[0] - x, target[1] - y
            distance = math.hypot(dx, dy)
            if distance > self.tolerance:
                error = normalize_angle(math.atan2(dy, dx) - yaw)
                cmd.angular.z = max(-self.max_turn, min(self.max_turn, TURN_GAIN * error))
                cmd.linear.x = (min(self.max_speed, SPEED_GAIN * distance)
                                * max(0.0, math.cos(error)))
        self.pub.publish(cmd)

    def _execute(self, goal: ServerGoalHandle) -> NavigateToPose.Result:
        '''
        Follow a goal until it is reached, canceled or replaced by another one.

        Parameters:
        ------------------
        goal: goal accepted by the action server.

        Return:
        -----------
        Empty result (the status of the goal says how it ended).
        '''
        self.active_goal = goal
        p = goal.request.pose.pose.position
        target = (p.x, p.y)
        self.target = target
        feedback = NavigateToPose.Feedback()

        while rclpy.ok():
            if self.active_goal is not goal:
                goal.abort()
                break
            if goal.is_cancel_requested:
                self.target = None
                goal.canceled()
                break
            if self.pose is not None:
                distance = math.dist(target, self.pose[:2])
                if distance <= self.tolerance:
                    self.target = None
                    goal.succeed()
                    break
                feedback.distance_remaining = distance
                goal.publish_feedback(feedback)
            time.sleep(CONTROL_PERIOD_S)
        return NavigateToPose.Result()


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
    node = SimpleNavNode()
    executor = MultiThreadedExecutor()     # the action and the control run at the same time
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
