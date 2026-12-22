"""Perfect localization (localization: ground_truth): publishes map -> odom of a robot from
its real pose in Gazebo, instead of AMCL.

The map frame is the same as the Gazebo world (arena centered in (0, 0)), so the real pose is
used as it is. It runs in the namespace of the robot, with /tf remapped to tf.
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from escondite_ri.geometry import yaw_from_quaternion

PUBLISH_PERIOD_S = 0.05


class GtLocalizationNode(Node):
    '''
    Publishes the map -> odom transform that puts the robot in its real pose.

    Attributes:
    ------------------
    map_frame: name of the map frame.
    odom_frame: name of the odometry frame.
    base_frame: name of the robot frame.
    tolerance: seconds the transform is dated in the future, like AMCL does, so that Nav2
        does not reject it.
    real_pose: last (x, y, yaw) of the robot in Gazebo, or None.
    '''

    def __init__(self) -> None:
        '''
        Read the parameters and connect the topics.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('gt_localization')
        self.map_frame = self.declare_parameter('map_frame', 'map').value
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.base_frame = self.declare_parameter('base_frame', 'base_link').value
        self.tolerance = self.declare_parameter('transform_tolerance', 0.2).value

        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        self.real_pose = None
        # The simulated Create 3 publishes it as best effort
        self.create_subscription(Odometry, 'sim_ground_truth_pose', self._on_pose,
                                 qos_profile_sensor_data)
        self.create_timer(PUBLISH_PERIOD_S, self._publish)
        self.get_logger().info('Ground truth localization: publishing map -> odom')

    def _on_pose(self, msg: Odometry) -> None:
        '''
        Store the real pose of the robot.

        Parameters:
        ------------------
        msg: pose of the robot in Gazebo.

        Return:
        -----------
        None.
        '''
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.real_pose = (p.x, p.y, yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def _publish(self) -> None:
        '''
        Publish map -> odom = (map -> base_link) * (odom -> base_link)^-1.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        if self.real_pose is None:
            return
        try:
            odom = self.buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except TransformException:
            return
        odom_x, odom_y = odom.transform.translation.x, odom.transform.translation.y
        q = odom.transform.rotation
        map_x, map_y, map_yaw = self.real_pose
        yaw = map_yaw - yaw_from_quaternion(q.x, q.y, q.z, q.w)
        c, s = math.cos(yaw), math.sin(yaw)

        tf = TransformStamped()
        tf.header.stamp = (self.get_clock().now() + Duration(seconds=self.tolerance)).to_msg()
        tf.header.frame_id = self.map_frame
        tf.child_frame_id = self.odom_frame
        tf.transform.translation.x = map_x - (c * odom_x - s * odom_y)
        tf.transform.translation.y = map_y - (s * odom_x + c * odom_y)
        tf.transform.rotation.z = math.sin(yaw / 2)
        tf.transform.rotation.w = math.cos(yaw / 2)
        self.broadcaster.sendTransform(tf)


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
    node = GtLocalizationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
