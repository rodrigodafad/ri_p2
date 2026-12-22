"""Tests of the belief filter and the line of sight."""
import math

import numpy as np
import pytest

from escondite_ri.belief_logic import BeliefFilter, line_of_sight, visible_cells

CAMERA = {'cell_size': 0.5, 'fov': math.radians(75.0), 'max_range': 5.0}


@pytest.fixture
def obstacles() -> np.ndarray:
    '''10 x 10 arena with walls and a vertical box in column 5.'''
    matrix = np.ones((10, 10), np.int8)
    matrix[1:-1, 1:-1] = 0
    matrix[4:7, 5] = 1
    return matrix


def test_line_of_sight(obstacles: np.ndarray) -> None:
    '''The box blocks the view of the cells behind it.'''
    assert not line_of_sight((5, 3), (5, 7), obstacles)
    assert line_of_sight((2, 3), (2, 7), obstacles)
    visible = visible_cells((5, 3), 0.0, obstacles, **CAMERA)
    assert (5, 4) in visible
    assert (5, 7) not in visible


def test_seen_cells_lose_probability(obstacles: np.ndarray) -> None:
    '''Without detections, the probability moves from the seen cells to the hidden ones.'''
    belief = BeliefFilter(obstacles)
    before = belief.belief[5, 7]
    assert belief.belief.sum() == pytest.approx(1.0)
    belief.update((5, 3), 0.0, [], **CAMERA)
    assert belief.belief[5, 4] < belief.belief[5, 7]
    assert belief.belief[5, 7] > before


def test_detection_and_diffusion(obstacles: np.ndarray) -> None:
    '''A detection concentrates the belief, and the prediction spreads it again.'''
    belief = BeliefFilter(obstacles)
    initial_entropy = belief.entropy()
    belief.update((5, 6), 0.0, [(5, 7)], **CAMERA)
    assert np.unravel_index(belief.belief.argmax(), obstacles.shape) == (5, 7)
    assert belief.entropy() < initial_entropy
    peak = belief.belief[5, 7]
    belief.predict(0.2)
    assert belief.belief[5, 7] < peak
    assert belief.belief.sum() == pytest.approx(1.0)
    assert (belief.belief[obstacles != 0] == 0.0).all()
