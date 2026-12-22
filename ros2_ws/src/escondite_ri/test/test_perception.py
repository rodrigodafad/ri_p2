"""Tests of the detection of the rival and its projection to the map."""
import math

import numpy as np
import pytest

from escondite_ri.perception_logic import (detect_band, horizontal_angle, lidar_distance,
                                           project_to_map)

MIN_AREA_PX = 80
WINDOW = math.radians(4.0)


def image_with_band(rows: slice, cols: slice, color: list[int]) -> np.ndarray:
    '''Gray image with a rectangle of a color.'''
    image = np.full((120, 160, 3), 120, np.uint8)
    image[rows, cols] = color
    return image


@pytest.mark.parametrize('encoding, pixel, color, other', [
    ('rgb8', [230, 20, 20], 'red', 'blue'),
    ('bgr8', [240, 40, 10], 'blue', 'red'),
])
def test_detects_only_its_color(encoding: str, pixel: list[int], color: str, other: str) -> None:
    '''The band is found in its place, and not when looking for the other color.'''
    image = image_with_band(slice(80, 95), slice(100, 120), pixel)
    u, confidence = detect_band(image, encoding, color, MIN_AREA_PX)
    assert u == pytest.approx(109.5, abs=1.0)
    assert 0.0 < confidence <= 1.0
    assert detect_band(image, encoding, other, MIN_AREA_PX) is None


def test_ignores_small_bands() -> None:
    '''A blob below the minimum area is not a detection.'''
    image = image_with_band(slice(80, 84), slice(100, 104), [230, 20, 20])
    assert detect_band(image, 'rgb8', 'red', MIN_AREA_PX) is None


def test_horizontal_angle() -> None:
    '''The center of the image is the front of the robot, and the left is positive.'''
    assert horizontal_angle(160.0, 160.0, 200.0) == pytest.approx(0.0)
    assert horizontal_angle(110.0, 160.0, 200.0) > 0.0


def test_lidar_distance() -> None:
    '''It takes the closest valid ray of the window, ignoring the infinite ones.'''
    n = 360
    increment = 2.0 * math.pi / n
    angle = horizontal_angle(110.0, 160.0, 200.0)
    ranges = np.full(n, 7.5)
    index = round((angle + math.pi) / increment)
    ranges[index] = 2.5
    ranges[index + 1] = np.inf
    scan = (ranges, -math.pi, increment, 0.12)
    assert lidar_distance(*scan, 12.0, angle, WINDOW) == pytest.approx(2.5)
    assert lidar_distance(*scan, 2.0, angle, WINDOW) is None


def test_project_to_map() -> None:
    '''Something 2 m ahead of a robot that looks north is 2 m to the north.'''
    assert project_to_map((1.0, -1.0, math.pi / 2.0), 2.0, 0.0) == pytest.approx((1.0, 1.0))
