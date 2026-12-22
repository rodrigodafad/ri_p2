"""Tests of scripts/make_config.py, which writes the configuration of demo.sh."""
import math
import os
import sys
from pathlib import Path

import pytest

from escondite_ri import match_config
from escondite_ri.comun.grid import Grid

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from make_config import PKG, make_config  # noqa: E402

WORLDS = sorted(path.stem for path in Path(PKG, 'worlds').glob('*.sdf'))


@pytest.mark.parametrize('world', WORLDS)
def test_robots_start_in_free_cells(world: str) -> None:
    '''In every map, the robots start apart from each other and from the obstacles.'''
    cfg = make_config(world, '5v5', 'qlearning', 'greedy', 60.0)
    grid = Grid(os.path.join(PKG, 'maps', f'{world}.yaml'), match_config.cell_size(cfg))
    assert grid.cell_size == 0.5
    poses = [(x, y) for _, _, x, y, _, _ in match_config.list_robots(cfg)]
    assert len(poses) == 10
    for i, pose in enumerate(poses):
        assert grid.obstacles[grid.world_to_cell(*pose)] == 0
        assert all(math.dist(pose, other) >= grid.cell_size for other in poses[:i])


def test_brains_and_rules() -> None:
    '''Only the team with perception plays without knowing where its rivals are.'''
    cfg = make_config('arena_9x9_cajas', '2v2', 'perception', 'qlearning', 90.0)
    police, thief = cfg['robots']['seeker_1'], cfg['robots']['hider_1']
    assert police['brain'] == 'uncertainty' and not police['knows_rivals']
    assert thief['brain'] == 'rl' and thief['knows_rivals'] and thief['rl_model']
    assert cfg['rules']['time_limit'] == 90.0
    assert cfg['rules']['hiding_time'] > 0.0
    cfg = make_config('arena_9x9_cajas', '1v1', 'voronoi', 'random', 90.0)
    assert cfg['rules']['capture_mode'] == 'grid' and cfg['rules']['hiding_time'] == 0.0
