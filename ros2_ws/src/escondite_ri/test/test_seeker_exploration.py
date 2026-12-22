"""Search of the police of branch B without ROS: real map, with simulated camera and belief."""
import math
import os

import numpy as np
import pytest

from escondite_ri.belief_logic import BeliefFilter, visible_cells
from escondite_ri.brain_logic import STAY, Observation, UncertaintyBrain
from escondite_ri.comun import actions
from escondite_ri.comun.grid import Grid
from escondite_ri.comun.rules import is_captured

MAP = os.path.join(os.path.dirname(__file__), '..', 'maps', 'arena_9x9_cajas.yaml')
START = (-0.8, 0.0)              # m, like seeker_0 in match.yaml
FOV = math.radians(75.0)
MAX_RANGE = 5.0                  # m, like perception.max_range_m in match.yaml
STEP_S = 2.0                     # time of a decision
DIFFUSION = 0.03


@pytest.fixture(scope='module')
def grid() -> Grid:
    '''Decision grid of the map.'''
    return Grid(MAP)


def steps_to_capture(grid: Grid, hiding_place: tuple[float, float], max_steps: int) -> int | None:
    '''Decisions needed to catch a thief that stays still, or None if it is not caught.'''
    obstacles = grid.obstacles
    brain, belief = UncertaintyBrain('seeker'), BeliefFilter(obstacles)
    hider, cell, yaw = grid.world_to_cell(*hiding_place), grid.world_to_cell(*START), 0.0
    visits = np.zeros(obstacles.shape, int)
    last, age = None, math.inf
    for step in range(max_steps):
        if is_captured(hider, [cell]):
            return step
        seen = hider in visible_cells(cell, yaw, obstacles, grid.cell_size, FOV, MAX_RANGE)
        last, age = (hider, 0.0) if seen else (last, age + STEP_S)
        belief.predict(DIFFUSION)
        belief.update(cell, yaw, [hider] if seen else [], grid.cell_size, FOV, MAX_RANGE)
        visits[cell] += 1
        action = brain.decide(Observation(
            cell, obstacles, visits, rivals=[hider] if seen else [], last_detection=last,
            detection_age=age, belief=belief.belief))
        if action != STAY:
            dr, dc = actions.MOVES[action]
            yaw = math.atan2(-dr, dc)
            cell = actions.apply_action(cell, action, obstacles)
    return None


def test_uniform_belief_explores_nearby(grid: Grid) -> None:
    '''With a uniform belief, the target is close and not the first cell of the matrix.'''
    cell = grid.world_to_cell(*START)
    obs = Observation(cell, grid.obstacles, np.zeros(grid.shape, int),
                      belief=BeliefFilter(grid.obstacles).belief)
    target = UncertaintyBrain('seeker').exploration_target(obs)
    assert max(abs(target[0] - cell[0]), abs(target[1] - cell[1])) <= 3


@pytest.mark.parametrize('hiding_place', [(4.25, 4.25), (4.25, -4.25), (-4.25, -4.25),
                                          (-4.25, 4.25), (0.0, 4.25), (4.25, 0.0)])
def test_finds_a_still_thief_in_80_seconds(grid: Grid, hiding_place: tuple) -> None:
    '''The police finds the thief in any corner or wall.'''
    assert steps_to_capture(grid, hiding_place, max_steps=41) is not None
