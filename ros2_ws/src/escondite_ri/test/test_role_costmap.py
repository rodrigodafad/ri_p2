"""Tests of role_costmap_logic on the real map with boxes."""
import os

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

from escondite_ri.role_costmap_logic import (FREE, OCCUPIED, UNKNOWN, WALL, load_map,
                                             role_costs, to_occupancy_data)

MAP = os.path.join(os.path.dirname(__file__), '..', 'maps', 'arena_9x9_cajas.yaml')


@pytest.fixture(scope='module')
def arena() -> tuple[np.ndarray, dict]:
    '''State and information of the map.'''
    return load_map(MAP)


def pixel(arena: tuple[np.ndarray, dict], x: float, y: float) -> tuple[int, int]:
    '''Pixel (row, column) of a point of the map in meters.'''
    state, info = arena
    res, (x0, y0, _) = info['resolution'], info['origin']
    return state.shape[0] - 1 - int((y - y0) / res), int((x - x0) / res)


@pytest.mark.parametrize('role', ['seeker', 'hider'])
def test_free_cells_are_never_lethal(arena: tuple[np.ndarray, dict], role: str) -> None:
    '''The costs of the free cells stay in range, and the walls are still occupied.'''
    state, info = arena
    costs = role_costs(state, info['resolution'], role, max_cost=80)
    assert costs[state == FREE].min() >= 0 and costs[state == FREE].max() <= 80
    assert (costs[state == WALL] == OCCUPIED).all()
    assert (costs[state == UNKNOWN] == UNKNOWN).all()


def test_roles_are_opposite(arena: tuple[np.ndarray, dict]) -> None:
    '''The seeker pays more than the hider next to the obstacles, and less in the open.'''
    state, info = arena
    seeker = role_costs(state, info['resolution'], 'seeker')
    hider = role_costs(state, info['resolution'], 'hider')
    distance = distance_transform_edt(state == FREE) * info['resolution']
    near = (state == FREE) & (distance < 0.5)
    far = (state == FREE) & (distance > 1.5)
    assert seeker[near].mean() > hider[near].mean()
    assert seeker[far].mean() < hider[far].mean()


def test_center_is_expensive_for_the_hider(arena: tuple[np.ndarray, dict]) -> None:
    '''A corner of the arena is cheaper than its center.'''
    state, info = arena
    costs = role_costs(state, info['resolution'], 'hider')
    assert state[pixel(arena, 0.0, 0.0)] == FREE
    assert costs[pixel(arena, -4.0, -4.0)] < costs[pixel(arena, 0.0, 0.0)]


def test_occupancy_order() -> None:
    '''The bottom row of the matrix goes first in the OccupancyGrid.'''
    assert to_occupancy_data(np.arange(6).reshape(2, 3)) == [3, 4, 5, 0, 1, 2]
