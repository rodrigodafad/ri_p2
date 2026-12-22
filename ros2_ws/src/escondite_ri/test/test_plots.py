"""Tests of scripts/generate_plots.py with results saved by the referee."""
import os
import sys
from pathlib import Path

import pytest

from escondite_ri.referee_logic import Referee, save_match

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
from generate_plots import generate_report  # noqa: E402


def play(directory: Path, sim_mode: str, world: str, seekers: int, hiders: int,
         brains: tuple[str, str], caught: bool, coverage: float = 0.0) -> None:
    '''Play a short match, with or without capture, and save it.'''
    police = [f'seeker_{i}' for i in range(seekers)]
    thieves = [f'hider_{i}' for i in range(hiders)]
    referee = Referee(police, thieves, initial_wait=0.5, hiding_time=0.0, time_limit=3.0)
    for robot in police:
        referee.update_pose(robot, 0.0, 0.0)
        referee.update_metrics(robot, {'coverage_pct': coverage, 'nav2_recoveries': 1,
                                       'entropy': 3.2})
    for robot in thieves:
        referee.update_pose(robot, 2.0, 0.0)
    referee.update(0.5)
    referee.update(1.2)
    if caught:
        referee.update_pose(police[0], 1.8, 0.0)
    referee.update(2.0)
    save_match(str(directory), referee.summary(
        {'sim_mode': sim_mode, 'world': world, 'localization': 'ground_truth',
         'seeker_brain': brains[0], 'hider_brain': brains[1]}))


def test_tables(tmp_path: Path) -> None:
    '''Two matches with the same configuration are averaged.'''
    for caught in (True, False):
        play(tmp_path, 'tb4', 'arena_9x9_cajas', 1, 1, ('rl', 'remote_occlusion'), caught, 42.5)
    report = generate_report(str(tmp_path))
    assert len(report['summary']) == 1
    assert report['summary'][0]['capture_rate'] == pytest.approx(50.0)
    text = Path(report['md']).read_text(encoding='utf-8')
    assert '50.0' in text and '42.5' in text
    assert r'remote\_occlusion' in Path(report['tex']).read_text(encoding='utf-8')


def test_comparisons(tmp_path: Path) -> None:
    '''There is a row per configuration, and a figure per comparison.'''
    play(tmp_path, 'fast', 'arena_9x9_vacio', 1, 1, ('rl', 'rl'), True)
    play(tmp_path, 'fast', 'arena_9x9_cajas', 2, 2, ('rl', 'rl'), False)
    play(tmp_path, 'fast', 'arena_9x9_cajas', 3, 2, ('rl', 'rl'), False)
    play(tmp_path, 'fast', 'arena_9x9_cajas', 1, 1, ('rl', 'voronoi'), True)
    play(tmp_path, 'fast', 'arena_9x9_cajas', 1, 1, ('greedy', 'greedy'), False)
    play(tmp_path, 'tb4', 'arena_9x9_cajas', 1, 1, ('rl', 'rl'), True, 55.0)
    report = generate_report(str(tmp_path), str(tmp_path / 'out'))
    assert len(report['summary']) == 6
    text = Path(report['md']).read_text(encoding='utf-8')
    for word in ('1v1', '2v2', '3v2', 'fast', 'tb4', 'voronoi', 'greedy'):
        assert word in text
    assert {os.path.basename(path) for path in report['pngs']} == {
        'captures.png', 'distances.png', 'navigation.png', 'rl_teams_and_maps.png',
        'entropy.png'}
