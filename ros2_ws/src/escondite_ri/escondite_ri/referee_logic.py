"""Rules of the match and its metrics (no ROS)."""
import csv
import json
import math
import os
from collections.abc import Callable
from datetime import datetime, timezone

from escondite_ri.comun.rules import CAPTURE_RADIUS, is_captured

# Phases of the match, with the same values as in GameState.msg
WAITING = 0
HIDING = 1
SEARCHING = 2
SEEKERS_WIN = 3
HIDERS_WIN = 4
PHASE_NAMES = ['WAITING', 'HIDING', 'SEARCHING', 'SEEKERS_WIN', 'HIDERS_WIN']
WINNERS = {SEEKERS_WIN: 'seeker', HIDERS_WIN: 'hider'}

ENTROPY_PERIOD_S = 1.0      # time between two samples of the entropy of the police

CSV_NAME = 'matches.csv'
CSV_FIELDS = [
    'timestamp_utc', 'sim_mode', 'world', 'teams', 'n_seekers', 'n_hiders', 'localization',
    'seeker_brain', 'hider_brain', 'winner', 'search_time_s', 'total_time_s', 'n_captured',
    'seeker_mean_distance_m', 'hider_mean_distance_m', 'total_distance_m',
    'final_min_distance_m', 'seeker_coverage_pct', 'nav2_recoveries_total',
    'seeker_final_entropy', 'capture_mode', 'capture_radius_m',
]


def mean(values: list[float]) -> float:
    '''
    Mean of a list.

    Parameters:
    ------------------
    values: numbers to average.

    Return:
    -----------
    Mean, or 0 if the list is empty.
    '''
    return sum(values) / len(values) if values else 0.0


class Referee:
    '''
    State machine of a match between N seekers (police) and M hiders (thieves).

    Attributes:
    ------------------
    seekers: names of the police robots.
    hiders: names of the thief robots.
    durations: seconds that each phase lasts at most, by phase.
    capture_radius: capture distance in meters, for the 'meters' mode.
    to_cell: function from (x, y) to cell, or None to capture by distance in meters.
    capture_radius_cells: capture distance in cells, for the 'grid' mode.
    phase: current phase.
    phase_time: seconds since the phase started.
    total_time: seconds since the match started.
    search_time: seconds of searching.
    poses: last (x, y) of each robot, in meters.
    distances: meters covered by each robot.
    capture_times: {thief: second of the search in which it was caught}, in order.
    robot_metrics: last metrics sent by each brain.
    entropy_series: samples of the mean entropy of the police.
    '''

    def __init__(self, seekers: list[str], hiders: list[str], initial_wait: float = 5.0,
                 hiding_time: float = 15.0, time_limit: float = 120.0,
                 capture_radius: float = 0.75,
                 to_cell: Callable[[float, float], tuple[int, int]] | None = None,
                 capture_radius_cells: int = CAPTURE_RADIUS) -> None:
        '''
        Start a match in the waiting phase.

        Parameters:
        ------------------
        seekers: names of the police robots.
        hiders: names of the thief robots.
        initial_wait: seconds before the match starts.
        hiding_time: seconds of advantage of the thieves (0 = no hiding phase).
        time_limit: seconds the police have to catch all the thieves.
        capture_radius: capture distance in meters.
        to_cell: function from (x, y) to cell. If it is given, the capture is by cells, as in
            the training, and not by meters.
        capture_radius_cells: capture distance in cells.

        Return:
        -----------
        None.
        '''
        if not seekers or not hiders:
            raise ValueError('There must be at least one seeker and one hider')
        self.seekers = list(seekers)
        self.hiders = list(hiders)
        self.durations = {WAITING: initial_wait, HIDING: hiding_time, SEARCHING: time_limit}
        self.capture_radius = capture_radius
        self.to_cell = to_cell
        self.capture_radius_cells = capture_radius_cells

        self.phase = WAITING
        self.phase_time = 0.0
        self.total_time = 0.0
        self.search_time = 0.0
        self.poses = {}
        self.distances = {robot: 0.0 for robot in self.seekers + self.hiders}
        self.capture_times = {}
        self.robot_metrics = {}
        self.entropy_series = []

    @property
    def finished(self) -> bool:
        '''
        Check if the match is over.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        True if one of the teams has won.
        '''
        return self.phase in WINNERS

    @property
    def free_hiders(self) -> list[str]:
        '''
        Thieves that have not been caught.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Names of the thieves.
        '''
        return [hider for hider in self.hiders if hider not in self.capture_times]

    @property
    def phase_time_left(self) -> float:
        '''
        Time left in the current phase.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Seconds (0 if the match is over).
        '''
        return max(0.0, self.durations.get(self.phase, 0.0) - self.phase_time)

    def update_pose(self, robot: str, x: float, y: float) -> None:
        '''
        Store the real position of a robot and add the distance it has covered (until it is
        caught).

        Parameters:
        ------------------
        robot: name of the robot.
        x: x coordinate in meters.
        y: y coordinate in meters.

        Return:
        -----------
        None.
        '''
        playing = self.phase in (HIDING, SEARCHING) and robot not in self.capture_times
        if playing and robot in self.poses:
            self.distances[robot] += math.dist(self.poses[robot], (x, y))
        self.poses[robot] = (x, y)

    def update_metrics(self, robot: str, metrics: dict) -> None:
        '''
        Store the last metrics of a robot.

        Parameters:
        ------------------
        robot: name of the robot.
        metrics: metrics sent by its brain.

        Return:
        -----------
        None.
        '''
        self.robot_metrics[robot] = metrics

    def min_distance(self) -> float:
        '''
        Distance between the closest police agent and free thief.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Distance in meters (0 if all the thieves are caught or a pose is missing).
        '''
        return min((math.dist(self.poses[s], self.poses[h])
                    for s in self.seekers for h in self.free_hiders
                    if s in self.poses and h in self.poses), default=0.0)

    def is_caught(self, hider: str) -> bool:
        '''
        Check the capture rule for a thief.

        Parameters:
        ------------------
        hider: name of the thief.

        Return:
        -----------
        True if a police agent has reached it.
        '''
        if self.to_cell is None:
            return any(math.dist(self.poses[s], self.poses[hider]) <= self.capture_radius
                       for s in self.seekers)
        seeker_cells = [self.to_cell(*self.poses[s]) for s in self.seekers]
        return is_captured(self.to_cell(*self.poses[hider]), seeker_cells,
                           self.capture_radius_cells)

    def _sample_entropy(self) -> None:
        '''
        Store the mean entropy of the police, if their brains have sent it.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        values = [self.robot_metrics[s]['entropy'] for s in self.seekers
                  if 'entropy' in self.robot_metrics.get(s, {})]
        if values:
            self.entropy_series.append({'t_s': round(self.search_time, 2),
                                        'seeker_entropy': round(mean(values), 4)})

    def _change_phase(self, phase: int) -> None:
        '''
        Start another phase.

        Parameters:
        ------------------
        phase: phase to start.

        Return:
        -----------
        None.
        '''
        self.phase = phase
        self.phase_time = 0.0

    def _search(self, dt: float) -> None:
        '''
        Advance the searching phase: captures, entropy and end of the match.

        Parameters:
        ------------------
        dt: seconds since the last call.

        Return:
        -----------
        None.
        '''
        self.search_time += dt
        for hider in self.free_hiders:
            if self.is_caught(hider):
                self.capture_times[hider] = self.search_time

        over = not self.free_hiders or self.phase_time_left <= 0.0
        last = self.entropy_series[-1]['t_s'] if self.entropy_series else -math.inf
        if over or self.search_time - last >= ENTROPY_PERIOD_S:
            self._sample_entropy()
        if over:
            self._change_phase(HIDERS_WIN if self.free_hiders else SEEKERS_WIN)

    def update(self, dt: float) -> None:
        '''
        Advance the match. It does not start until the pose of every robot is known.

        Parameters:
        ------------------
        dt: seconds since the last call.

        Return:
        -----------
        None.
        '''
        if self.finished or len(self.poses) < len(self.distances):
            return
        self.total_time += dt
        self.phase_time += dt
        if self.phase == SEARCHING:
            self._search(dt)
        elif self.phase_time_left <= 0.0:
            hide = self.phase == WAITING and self.durations[HIDING] > 0.0
            self._change_phase(HIDING if hide else SEARCHING)

    def summary(self, extra: dict) -> dict:
        '''
        Summary of the match, ready to be saved.

        Parameters:
        ------------------
        extra: data the referee does not know (sim_mode, world, localization and brains).

        Return:
        -----------
        Dictionary with the fields of CSV_FIELDS and the details of each robot.
        '''
        seeker_distances = [self.distances[s] for s in self.seekers]
        hider_distances = [self.distances[h] for h in self.hiders]
        seeker_metrics = [self.robot_metrics[s] for s in self.seekers if s in self.robot_metrics]
        return {
            'timestamp_utc': datetime.now(timezone.utc).isoformat(),
            **extra,
            'teams': f'{len(self.seekers)}v{len(self.hiders)}',
            'n_seekers': len(self.seekers),
            'n_hiders': len(self.hiders),
            'winner': WINNERS.get(self.phase, 'none'),
            'final_phase': PHASE_NAMES[self.phase],
            'total_time_s': round(self.total_time, 3),
            'search_time_s': round(self.search_time, 3),
            'n_captured': len(self.capture_times),
            'capture_times_s': {h: round(t, 3) for h, t in self.capture_times.items()},
            'capture_mode': 'meters' if self.to_cell is None else 'grid',
            'capture_radius_m': self.capture_radius,
            'distances_m': {robot: round(d, 3) for robot, d in self.distances.items()},
            'seeker_mean_distance_m': round(mean(seeker_distances), 3),
            'hider_mean_distance_m': round(mean(hider_distances), 3),
            'total_distance_m': round(sum(seeker_distances + hider_distances), 3),
            'final_min_distance_m': round(self.min_distance(), 3),
            'seeker_coverage_pct': round(
                mean([m.get('coverage_pct', 0.0) for m in seeker_metrics]), 2),
            'seeker_final_entropy': round(
                mean([m.get('entropy', 0.0) for m in seeker_metrics]), 4),
            'nav2_recoveries_total': sum(
                m.get('nav2_recoveries', 0) for m in self.robot_metrics.values()),
            'robot_metrics': self.robot_metrics,
            'entropy_series': self.entropy_series,
        }


def brain_names(cfg: dict) -> dict[str, str]:
    '''
    Brain of each team, taken from its first robot.

    Parameters:
    ------------------
    cfg: configuration of the match.

    Return:
    -----------
    Dictionary with seeker_brain and hider_brain.
    '''
    names = {}
    for role in ('seeker', 'hider'):
        robots = [r for name, r in cfg['robots'].items() if name.startswith(role)]
        names[f'{role}_brain'] = robots[0]['brain']
    return names


def save_match(directory: str, summary: dict) -> str:
    '''
    Save a match in its own JSON file and add a row to the CSV of the folder.

    Parameters:
    ------------------
    directory: folder of the results (it is created if it does not exist).
    summary: dictionary returned by Referee.summary.

    Return:
    -----------
    Path to the JSON file.
    '''
    os.makedirs(directory, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    json_path = os.path.join(directory, f'match_{stamp}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    csv_path = os.path.join(directory, CSV_NAME)
    is_new = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        if is_new:
            writer.writeheader()
        writer.writerow(summary)
    return json_path
