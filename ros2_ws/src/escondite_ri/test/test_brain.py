"""Tests of the brains and of the goals sent to Nav2."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from escondite_ri.brain_logic import (Observation, QLearningBrain, RandomBrain,
                                      RemoteOcclusionBrain, UncertaintyBrain, create_brain,
                                      policy_field, should_replace_goal)
from escondite_ri.comun import actions
from escondite_ri.comun.agent_state import DistanceMaps, free_area, rl_state

N, NE, E, SE, S, SW, W, NW = range(1, 9)


@pytest.fixture
def obstacles() -> np.ndarray:
    '''10 x 10 arena with walls around it.'''
    matrix = np.ones((10, 10), np.int8)
    matrix[1:-1, 1:-1] = 0
    return matrix


def observe(obstacles: np.ndarray, cell: tuple[int, int] = (5, 5), **known) -> Observation:
    '''Observation of a robot that has not visited any cell.'''
    return Observation(cell, obstacles, np.zeros(obstacles.shape, int), **known)


def save_table(path: Path, key: tuple, value: object, mode: str, factored: bool) -> str:
    '''Save a police table with one entry, with the same format as the training.'''
    with open(path, 'wb') as f:
        pickle.dump({'police': {key: value}, 'thief': {}, 'state_mode': mode,
                     'factored': factored}, f)
    return str(path)


def east_key(obs: Observation, mode: str) -> tuple:
    '''Entry of a factored table for moving east.'''
    distance, codes, ally = rl_state(obs.cell, obs.rivals, obs.allies, obs.obstacles,
                                     DistanceMaps(obs.obstacles), True, mode)
    return distance, ally, sum(code is not None for code in codes[1:]), codes[E]


def test_police_follows_a_recent_detection(obstacles: np.ndarray) -> None:
    '''It takes the shortest path, and ignores the detection when it is old.'''
    brain = create_brain('uncertainty', 'seeker')
    assert isinstance(brain, UncertaintyBrain)
    assert brain.decide(observe(obstacles, last_detection=(2, 8), detection_age=1.0)) == NE
    assert brain.decide(observe(obstacles, last_detection=(2, 8), detection_age=60.0)) == 0


def test_thief_moves_away_from_the_threat(obstacles: np.ndarray) -> None:
    '''With the police on its left, it goes to the right.'''
    brain = create_brain('remote_occlusion', 'hider')
    assert isinstance(brain, RemoteOcclusionBrain)
    action = brain.decide(observe(obstacles, last_detection=(5, 4), detection_age=1.0))
    assert action in (NE, E, SE)


def test_goal_replacement() -> None:
    '''A goal is replaced when the robot is close to it, sees the rival or enough time passes.'''
    far = {'distance_left': 1.8, 'preemption_distance': 0.4}
    near = {'distance_left': 0.35, 'preemption_distance': 0.4}
    assert should_replace_goal(None, (5, 8), **far, new_detection=False, goal_age=0.0)
    assert not should_replace_goal((5, 7), (5, 7), **near, new_detection=False, goal_age=9.0)
    assert should_replace_goal((5, 7), (5, 8), **near, new_detection=False, goal_age=0.5)
    assert not should_replace_goal((5, 7), (5, 8), **far, new_detection=False, goal_age=0.5)
    assert should_replace_goal((5, 7), (5, 8), **far, new_detection=True, goal_age=0.5)
    assert should_replace_goal((5, 7), (5, 8), **far, new_detection=False, goal_age=2.0)


def test_q_table_with_rows(obstacles: np.ndarray, tmp_path: Path) -> None:
    '''The state is the one of the training, and the best legal action is chosen.'''
    obs = observe(obstacles, allies=[(8, 1)], rivals=[(3, 8)])
    state = rl_state(obs.cell, obs.rivals, obs.allies, obstacles, DistanceMaps(obstacles), True,
                     'dist')
    assert state[0] == 3                           # moves to the rival
    assert state[1][E] == -1 and state[1][W] == 1  # closer and farther
    values = np.zeros(9)
    values[E] = 50.0
    path = save_table(tmp_path / 'q.pkl', state, values, 'dist', False)
    brain = create_brain('rl', 'seeker', rl_model=path)
    assert isinstance(brain, QLearningBrain)
    assert brain.decide(obs) == E


def test_factored_q_table(obstacles: np.ndarray, tmp_path: Path) -> None:
    '''Any action with the same code as the best one is valid.'''
    obs = observe(obstacles, rivals=[(3, 8)])
    key = east_key(obs, 'both')
    brain = create_brain('rl', 'seeker',
                         rl_model=save_table(tmp_path / 'q.pkl', key, 50.0, 'both', True))
    codes = rl_state(obs.cell, obs.rivals, [], obstacles, DistanceMaps(obstacles), True,
                     'both')[1]
    assert codes[brain.decide(obs)] == codes[E]

    utility, policy = policy_field(brain, obs)
    assert utility.shape == obstacles.shape and utility[5, 5] == 50.0
    assert codes[policy[5, 5]] == codes[E]
    maps = brain.distances(obstacles)
    policy_field(brain, obs)
    assert brain.distances(obstacles) is maps      # the distances are computed once


def test_policy_field_follows_the_belief(obstacles: np.ndarray) -> None:
    '''The police explores where the belief is, and the obstacles have no action.'''
    belief = np.zeros(obstacles.shape)
    belief[2, 7] = 0.9
    obs = observe(obstacles, (5, 3), belief=belief)
    brain = create_brain('uncertainty', 'seeker')
    assert brain.decide(obs) == NE
    utility, policy = policy_field(brain, obs)
    assert utility.shape == obstacles.shape
    assert policy[5, 3] == NE
    assert policy[0, 0] == 0
    assert policy_field(create_brain('random', 'seeker'), obs) is None


def test_heuristics(obstacles: np.ndarray) -> None:
    '''The police gets closer and the thief moves away; without rivals, they stay still.'''
    obs = observe(obstacles, allies=[(5, 2)], rivals=[(5, 7)])
    for name in ('greedy', 'voronoi'):
        assert create_brain(name, 'seeker').decide(obs) in (NE, E, SE)
        for role in ('seeker', 'hider'):
            assert create_brain(name, role).decide(observe(obstacles)) == 0
    assert create_brain('greedy', 'hider').decide(obs) in (SW, W, NW)

    cell = actions.apply_action(obs.cell, create_brain('voronoi', 'hider').decide(obs), obstacles)
    maps = DistanceMaps(obstacles)
    police = maps((5, 7))
    assert free_area(maps(cell), police) > free_area(maps(obs.cell), police)


def test_random_brain(obstacles: np.ndarray) -> None:
    '''It only chooses legal moves, and does not stay still if it can move.'''
    brain = create_brain('random', 'hider')
    assert isinstance(brain, RandomBrain)
    chosen = {brain.decide(observe(obstacles, (1, 1))) for _ in range(100)}
    assert chosen == {E, SE, S}


def test_unknown_brain() -> None:
    '''A wrong name is an error, instead of playing with another brain.'''
    with pytest.raises(ValueError):
        create_brain('chase', 'seeker')
