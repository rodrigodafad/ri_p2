"""Angle conversions shared by the nodes."""
import math


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    '''
    Rotation around the vertical axis of a quaternion.

    Parameters:
    ------------------
    x: x component of the quaternion.
    y: y component of the quaternion.
    z: z component of the quaternion.
    w: w component of the quaternion.

    Return:
    -----------
    Yaw in radians.
    '''
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def normalize_angle(angle: float) -> float:
    '''
    Equivalent angle in [-pi, pi].

    Parameters:
    ------------------
    angle: angle in radians.

    Return:
    -----------
    Angle in radians, between -pi and pi.
    '''
    return math.atan2(math.sin(angle), math.cos(angle))
