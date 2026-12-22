"""Detection of the rival (no ROS): color band in HSV, LiDAR distance and projection to the map."""
import math

import cv2
import numpy as np

# (low, high) HSV ranges of each band, in the OpenCV scale (H: 0..179, S and V: 0..255).
# Red is at both ends of the hue scale
HSV_RANGES = {
    'blue': [((95, 80, 45), (135, 255, 255))],
    'red': [((0, 80, 45), (12, 255, 255)), ((168, 80, 45), (179, 255, 255))],
}
TO_HSV = {'rgb8': cv2.COLOR_RGB2HSV, 'bgr8': cv2.COLOR_BGR2HSV}

FULL_CONFIDENCE_AREA = 0.02      # share of the image from which the confidence is 1
MIN_CONFIDENCE = 0.1


def detect_band(image: np.ndarray, encoding: str, color: str,
                min_area_px: int) -> tuple[float, float] | None:
    '''
    Find the largest blob of a color in the image.

    Parameters:
    ------------------
    image: (height, width, 3) uint8 image.
    encoding: 'rgb8' or 'bgr8'.
    color: 'red' or 'blue'.
    min_area_px: smallest area that counts as a detection, in pixels.

    Return:
    -----------
    (column of the center in pixels, confidence from 0 to 1), or None if there is no band.
    '''
    hsv = cv2.cvtColor(image, TO_HSV[encoding])
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    band = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(band)
    if area <= 0.0 or area < min_area_px:
        return None
    moments = cv2.moments(band)
    confidence = area / (FULL_CONFIDENCE_AREA * mask.size)
    return moments['m10'] / moments['m00'], min(1.0, max(MIN_CONFIDENCE, confidence))


def horizontal_angle(u: float, cx: float, fx: float) -> float:
    '''
    Direction of a column of the image.

    Parameters:
    ------------------
    u: column in pixels.
    cx: optical center in pixels.
    fx: focal length in pixels.

    Return:
    -----------
    Angle from the front of the robot in radians, positive to the left.
    '''
    return math.atan2(cx - u, fx)


def lidar_distance(ranges: np.ndarray, angle_min: float, angle_increment: float,
                   range_min: float, range_max: float, angle: float,
                   window: float) -> float | None:
    '''
    Distance to the closest obstacle in a direction.

    Parameters:
    ------------------
    ranges: distances of the scan in meters.
    angle_min: angle of the first ray in radians.
    angle_increment: angle between two rays in radians.
    range_min: shortest valid distance in meters.
    range_max: longest valid distance in meters.
    angle: direction to look at, in the LiDAR frame (radians).
    window: rays up to this angle from the direction are used (radians).

    Return:
    -----------
    Distance in meters, or None if there is no valid ray.
    '''
    ranges = np.asarray(ranges, np.float64)
    offsets = angle_min + np.arange(ranges.size) * angle_increment - angle
    offsets = np.abs(np.arctan2(np.sin(offsets), np.cos(offsets)))
    valid = (offsets <= window) & (ranges >= range_min) & (ranges <= range_max)
    # The minimum takes the closest edge of the rival and not the wall behind it
    return float(ranges[valid].min()) if valid.any() else None


def project_to_map(pose: tuple[float, float, float], distance: float,
                   angle: float) -> tuple[float, float]:
    '''
    Position in the map of something seen by the robot.

    Parameters:
    ------------------
    pose: (x, y, yaw) of the robot in the map, in meters and radians.
    distance: distance to the target in meters.
    angle: direction of the target from the front of the robot, in radians.

    Return:
    -----------
    (x, y) in meters.
    '''
    x, y, yaw = pose
    return x + distance * math.cos(yaw + angle), y + distance * math.sin(yaw + angle)
