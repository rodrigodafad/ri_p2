"""Tests of the rules of the match and the metrics it saves."""
import csv
import json
import os
from pathlib import Path

import pytest

from escondite_ri.referee_logic import (CSV_NAME, HIDERS_WIN, HIDING, SEARCHING, SEEKERS_WIN,
                                        WAITING, Referee, save_match)

EXTRA = {'sim_mode': 'tb4', 'world': 'arena_9x9_vacio', 'localization': 'ground_truth',
         'seeker_brain': 'rl', 'hider_brain': 'voronoi'}


def to_cell(x: float, y: float) -> tuple[int, int]:
    '''Cell of a point, with cells of 0.5 m and the origin in (-5, 5).'''
    return int((5.0 - y) // 0.5), int((x + 5.0) // 0.5)


def test_waits_for_all_the_poses() -> None:
    '''The match does not start until the pose of every robot is known.'''
    referee = Referee(['seeker_0'], ['hider_0'], initial_wait=2.0)
    referee.update_pose('seeker_0', -0.8, 0.0)
    referee.update(10.0)
    assert referee.phase == WAITING


def test_phases_and_capture() -> None:
    '''The captures only count while searching.'''
    referee = Referee(['seeker_0'], ['hider_0'], initial_wait=2.0, hiding_time=3.0,
                      time_limit=10.0)
    referee.update_pose('seeker_0', -0.8, 0.0)
    referee.update_pose('hider_0', 0.8, 0.0)
    referee.update(2.0)
    assert referee.phase == HIDING

    referee.update_pose('hider_0', -0.7, 0.0)      # next to the police, but still hiding
    referee.update(1.0)
    assert referee.phase == HIDING
    referee.update_pose('hider_0', 3.0, 0.0)
    referee.update(2.0)
    assert referee.phase == SEARCHING

    referee.update_pose('seeker_0', 2.5, 0.0)      # at 0.5 m
    referee.update(0.5)
    assert referee.phase == SEEKERS_WIN
    assert list(referee.capture_times) == ['hider_0']
    assert referee.free_hiders == []
    assert referee.distances['seeker_0'] == pytest.approx(3.3)


def test_thief_wins_when_the_time_is_over() -> None:
    '''Without captures, the thieves win.'''
    referee = Referee(['seeker_0'], ['hider_0'], initial_wait=1.0, hiding_time=0.0,
                      time_limit=4.0)
    referee.update_pose('seeker_0', -2.0, 0.0)
    referee.update_pose('hider_0', 2.0, 0.0)
    referee.update(1.0)
    assert referee.phase == SEARCHING
    referee.update(4.0)
    assert referee.phase == HIDERS_WIN
    assert referee.free_hiders == ['hider_0']


def test_teams_and_files(tmp_path: Path) -> None:
    '''The match goes on until all the thieves are caught, and the result is saved.'''
    referee = Referee(['seeker_0', 'seeker_1'], ['hider_0', 'hider_1'], initial_wait=0.5,
                      hiding_time=0.0)
    for robot, x, y in (('seeker_0', 0.0, 0.0), ('seeker_1', 3.0, 3.0), ('hider_0', 0.5, 0.0),
                        ('hider_1', -3.0, -3.0)):
        referee.update_pose(robot, x, y)
    referee.update(0.5)
    referee.update(0.1)
    assert referee.phase == SEARCHING
    assert referee.free_hiders == ['hider_1']

    referee.update_pose('hider_0', 5.3, 4.0)       # taken out of the arena: it does not count
    assert referee.distances['hider_0'] == 0.0
    referee.update_pose('seeker_1', -2.8, -3.0)
    referee.update(0.1)
    assert referee.phase == SEEKERS_WIN

    for _ in range(2):
        path = save_match(str(tmp_path), referee.summary(EXTRA))
    with open(path, encoding='utf-8') as f:
        assert json.load(f)['winner'] == 'seeker'
    with open(os.path.join(tmp_path, CSV_NAME), encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]['winner'] == 'seeker'
    assert rows[0]['teams'] == '2v2'
    assert rows[0]['sim_mode'] == 'tb4'
    assert rows[0]['hider_brain'] == 'voronoi'
    assert float(rows[0]['seeker_mean_distance_m']) > 0.0


def test_capture_by_cells() -> None:
    '''With cells, a thief is caught in a neighboring cell, also in diagonal.'''
    referee = Referee(['seeker_0'], ['hider_0'], initial_wait=0.5, hiding_time=0.0,
                      to_cell=to_cell)
    referee.update_pose('seeker_0', 0.25, -0.25)
    referee.update_pose('hider_0', 1.25, -0.25)    # two cells away
    referee.update(0.5)
    referee.update(0.1)
    assert referee.phase == SEARCHING
    referee.update_pose('hider_0', 0.75, 0.25)     # in diagonal
    referee.update(0.1)
    assert referee.phase == SEEKERS_WIN
    assert referee.summary(EXTRA)['capture_mode'] == 'grid'


def test_robot_metrics_and_entropy() -> None:
    '''The metrics of the brains reach the summary, with the last value of each one.'''
    referee = Referee(['seeker_0'], ['hider_0'], initial_wait=0.5, hiding_time=0.0,
                      time_limit=5.0)
    referee.update_pose('seeker_0', 0.0, 0.0)
    referee.update_pose('hider_0', 3.0, 0.0)
    referee.update_metrics('seeker_0', {'coverage_pct': 65.0, 'nav2_recoveries': 2,
                                        'entropy': 4.1})
    referee.update(0.5)
    referee.update(1.1)
    referee.update_metrics('seeker_0', {'coverage_pct': 70.0, 'nav2_recoveries': 3,
                                        'entropy': 2.5})
    referee.update(4.0)
    summary = referee.summary(EXTRA)
    assert summary['winner'] == 'hider'
    assert summary['seeker_coverage_pct'] == 70.0
    assert summary['nav2_recoveries_total'] == 3
    assert summary['seeker_final_entropy'] == 2.5
    assert [s['seeker_entropy'] for s in summary['entropy_series']] == [4.1, 2.5]
