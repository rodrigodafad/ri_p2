#!/usr/bin/env python3
"""Writes the configuration of a match from a few options. Used by demo.sh.

  python3 scripts/make_config.py --world arena_12x12_cajas --teams 5v3 \
      --police qlearning --thief voronoi --output /tmp/demo.yaml
"""
import argparse
import math
import os

import yaml

from escondite_ri.comun.grid import Grid
from escondite_ri.match_config import load_config

PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'escondite_ri')
MODEL = '/home/developer/ros2_ws/modelos/qlearning.pkl'
EPSILON = 0.05                   # random actions of the Q-learning brains, as in the evaluation
PERCEPTION = {'seeker': 'uncertainty', 'hider': 'remote_occlusion'}
BRAINS = ('random', 'greedy', 'voronoi', 'qlearning', 'perception')
MAX_TEAM = 5                     # robots per team
START = 0.36                     # distance of the teams to the center, in sides of the arena
SPREAD = 0.8                     # part of the arena that the robots of a team cover, from side to side


def start_points(grid: Grid, side: int, number: int) -> list[tuple[float, float]]:
    '''
    Start cells of one team: a column of robots at one side of the arena, each one in a
    different cell that has no obstacles around it.

    Parameters:
    ------------------
    grid: decision grid of the map.
    side: -1 for the left side of the arena and 1 for the right side.
    number: number of robots of the team.

    Return:
    -----------
    List of (x, y) of the cells, in meters.
    '''
    rows, cols = grid.shape
    centers = [grid.cell_to_world(r, c)
               for r in range(1, rows - 1) for c in range(1, cols - 1)
               if not grid.obstacles[r - 1:r + 2, c - 1:c + 2].any()]
    half = (rows - 2) * grid.cell_size / 2
    points = []
    for i in range(number):
        y = SPREAD * half * (2 * (i + 0.5) / number - 1)
        center = min((c for c in centers if c not in points),
                     key=lambda c: math.dist(c, (side * START * 2 * half, y)))
        points.append(center)
    return points


def make_robot(role: str, point: tuple[float, float], brain: str, epsilon: float) -> dict:
    '''
    Configuration of a robot.

    Parameters:
    ------------------
    role: 'seeker' (police) or 'hider' (thief).
    point: (x, y) where it starts, in meters.
    brain: one of BRAINS.
    epsilon: probability of a random action of the Q-learning brains.

    Return:
    -----------
    Entry of the robot in the configuration.
    '''
    robot = {'initial_pose': [float(point[0]), float(point[1]), 0.0 if role == 'seeker' else math.pi],
             'color': 'blue' if role == 'seeker' else 'red',
             'brain': brain, 'knows_rivals': brain != 'perception'}
    if brain == 'qlearning':
        robot.update(brain='rl', rl_model=MODEL, epsilon=epsilon)
    elif brain == 'perception':
        robot['brain'] = PERCEPTION[role]
    return robot


def make_config(world: str, teams: str, police: str, thief: str, round_time: float,
                epsilon: float = EPSILON, rate: float = 1.0, capture_radius: int = 1) -> dict:
    '''
    Configuration of a match. The rules are the ones of match.yaml if there is a team with
    perception, and the ones of match_rl.yaml otherwise.

    Parameters:
    ------------------
    world: name of the map.
    teams: number of police and thieves, like '3v2' (from 1 to MAX_TEAM each).
    police: brain of the police, one of BRAINS.
    thief: brain of the thieves, one of BRAINS.
    round_time: time limit of the search, in seconds.
    epsilon: probability of a random action of the Q-learning brains.
    rate: decisions per second of every brain.
    capture_radius: cells of distance at which a thief is captured.

    Return:
    -----------
    Content of the configuration.
    '''
    base = 'match.yaml' if 'perception' in (police, thief) else 'match_rl.yaml'
    cfg = load_config(os.path.join(PKG, 'config', base))
    grid = Grid(os.path.join(PKG, 'maps', f'{world}.yaml'))
    cells = grid.shape[0] - 2    # without the walls
    cfg['scenario'] = {'world': world, 'arena_size_m': cells * grid.cell_size, 'cells': cells}
    cfg['rules']['time_limit'] = round_time
    cfg['rules']['capture_radius_cells'] = capture_radius
    cfg['decision']['rate_hz'] = rate
    cfg['robots'] = {}
    for role, brain, side, number in zip(('seeker', 'hider'), (police, thief), (-1, 1),
                                         (int(n) for n in teams.split('v'))):
        for i, point in enumerate(start_points(grid, side, number)):
            cfg['robots'][f'{role}_{i}'] = make_robot(role, point, brain, epsilon)
    return cfg


def main() -> None:
    '''
    Read the options and write the file.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    parser = argparse.ArgumentParser(description='Writes the configuration of a match')
    parser.add_argument('--world', default='arena_9x9_cajas')
    parser.add_argument('--teams', default='1v1', help='police v thieves, from 1v1 to 5v5')
    parser.add_argument('--police', choices=BRAINS, default='qlearning')
    parser.add_argument('--thief', choices=BRAINS, default='qlearning')
    parser.add_argument('--round-time', type=float, default=120.0)
    parser.add_argument('--rate', type=float, default=1.0, help='decisions per second')
    parser.add_argument('--capture-radius', type=int, default=1, help='cells')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    police_n, thief_n = args.teams.split('v')
    if not (police_n.isdigit() and thief_n.isdigit() and 1 <= int(police_n) <= MAX_TEAM
            and 1 <= int(thief_n) <= MAX_TEAM):
        parser.error(f'--teams must be like 3v2, with each team from 1 to {MAX_TEAM}')
    cfg = make_config(args.world, args.teams, args.police, args.thief, args.round_time,
                      EPSILON, args.rate, args.capture_radius)
    with open(args.output, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == '__main__':
    main()
