"""Perception of a robot: camera (HSV) + LiDAR + tf2 -> /<robot>/detections."""
import math
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from escondite_interfaces.msg import RivalDetection
from escondite_ri import match_config
from escondite_ri.geometry import yaw_from_quaternion
from escondite_ri.perception_logic import (TO_HSV, detect_band, horizontal_angle,
                                           lidar_distance, project_to_map)

CHANNELS = 3      # of the rgb8 and bgr8 images


class PerceptionNode(Node):
    '''
    Looks for the color band of the rival in each image and publishes its position.

    Attributes:
    ------------------
    robot: name of the robot (its namespace).
    rival_role: role of the rival, 'seeker' or 'hider'.
    rival_color: color of the band of the rival.
    min_area_px: smallest band that counts as a detection, in pixels.
    max_range: longest distance that counts as a detection, in meters.
    lidar_window: half of the LiDAR window around the rival, in radians.
    camera_info: last calibration of the camera, or None.
    scan: last LiDAR scan, or None.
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
        super().__init__('perception_node')
        default = os.path.join(get_package_share_directory('escondite_ri'), 'config',
                               'match.yaml')
        cfg = match_config.load_config(self.declare_parameter('config', default).value)
        self.robot = self.get_namespace().strip('/')
        self.rival_role = 'hider' if match_config.role_of(self.robot) == 'seeker' else 'seeker'
        rival = match_config.team(cfg, self.rival_role)[0]
        self.rival_color = cfg['robots'][rival]['color']
        self.min_area_px = int(cfg['perception']['min_area_px'])
        self.max_range = float(cfg['perception']['max_range_m'])
        self.lidar_window = math.radians(
            float(self.declare_parameter('lidar_window_deg', 4.0).value))

        self.camera_info = None
        self.scan = None
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.pub = self.create_publisher(RivalDetection, 'detections', 10)
        self.create_subscription(CameraInfo, 'oakd/rgb/preview/camera_info',
                                 self._on_camera_info, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Image, 'oakd/rgb/preview/image_raw', self._on_image,
                                 qos_profile_sensor_data)
        self.get_logger().info(f'{self.robot}: looking for the {self.rival_color} band')

    def _on_camera_info(self, msg: CameraInfo) -> None:
        '''
        Store the calibration of the camera.

        Parameters:
        ------------------
        msg: calibration received.

        Return:
        -----------
        None.
        '''
        self.camera_info = msg

    def _on_scan(self, msg: LaserScan) -> None:
        '''
        Store the last scan.

        Parameters:
        ------------------
        msg: scan received.

        Return:
        -----------
        None.
        '''
        self.scan = msg

    def _pose_of(self, frame: str, parent: str) -> tuple[float, float, float] | None:
        '''
        Pose of a frame in another one.

        Parameters:
        ------------------
        frame: frame to locate.
        parent: frame the pose is given in.

        Return:
        -----------
        (x, y, yaw) in meters and radians, or None if the transform is not available.
        '''
        try:
            tf = self.buffer.lookup_transform(parent, frame, Time()).transform
        except TransformException:
            return None
        q = tf.rotation
        return tf.translation.x, tf.translation.y, yaw_from_quaternion(q.x, q.y, q.z, q.w)

    def _on_image(self, msg: Image) -> None:
        '''
        Look for the rival in an image and publish its position in the map.

        Parameters:
        ------------------
        msg: image received.

        Return:
        -----------
        None.
        '''
        if self.camera_info is None or self.scan is None or msg.encoding not in TO_HSV:
            return
        image = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.step // CHANNELS, CHANNELS)[:, :msg.width]
        band = detect_band(image, msg.encoding, self.rival_color, self.min_area_px)
        lidar = self._pose_of(self.scan.header.frame_id, 'base_link')
        robot = self._pose_of('base_link', 'map')
        if band is None or lidar is None or robot is None:
            return

        u, confidence = band
        angle = horizontal_angle(u, self.camera_info.k[2], self.camera_info.k[0])
        scan = self.scan
        distance = lidar_distance(
            scan.ranges, scan.angle_min, scan.angle_increment, scan.range_min,
            min(scan.range_max, self.max_range), angle - lidar[2], self.lidar_window)
        if distance is None:
            return

        detection = RivalDetection()
        detection.stamp = msg.header.stamp
        detection.observer = self.robot
        detection.detected_role = self.rival_role
        detection.x, detection.y = project_to_map(robot, distance, angle)
        detection.confidence = confidence
        self.pub.publish(detection)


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
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
