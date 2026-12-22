"""Referee of the fast mode (fast.launch.py): one round after another, without end.

Each round starts with the robots in random free cells and follows the same rules as a full
match. When it ends, the result is saved, the robots are teleported to new cells and another
one starts. It publishes /game/state like referee_node, so brain_node does not change.
"""
import math
import os
import random
import subprocess

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from nav_msgs.msg import Odometry
from rclpy.node import Node

from escondite_interfaces.msg import GameState, RobotMetrics
from escondite_ri import match_config
from escondite_ri.comun.grid import Grid
from escondite_ri.referee_logic import SEARCHING, WAITING, Referee, brain_names, save_match
from escondite_ri.referee_node import metrics_dict, state_msg

PERIOD_S = 0.1               # time between two checks of the rules
EXIT_DELAY_S = 0.5           # time to publish the last state before closing
PLACEMENT_TRIES = 500        # attempts to find cells far enough from each other
JAIL_MARGIN_M = 0.3          # distance from the edge of the map to the caught thieves
JAIL_TOP_M = 1.0             # distance from the top of the map to the first one
JAIL_GAP_M = 0.6             # distance between two caught thieves


class EndlessMatchNode(Node):
    '''
    Plays rounds in a row and teleports the robots between them.

    Attributes:
    ------------------
    cfg: configuration of the match.
    world: name of the Gazebo world.
    grid: decision grid of the map.
    round_time: maximum duration of a round in seconds.
    pause: seconds the robots stay still before and after each round.
    min_separation: cells between police and thieves at the start of a round.
    max_rounds: rounds to play (0 = no limit).
    results_dir: folder of the results ('' = do not save them).
    referee: rules of the current round.
    round_number: number of the current round (0 = not started).
    resting: True between two rounds.
    rest_time: seconds since the last round ended.
    wins: duration of the rounds won by the police.
    last_time: instant of the last check of the rules.
    '''

    def __init__(self) -> None:
        '''
        Read the configuration and connect the topics.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('endless_match_node')
        pkg = get_package_share_directory('escondite_ri')
        self.cfg = match_config.load_config(self.declare_parameter(
            'config', os.path.join(pkg, 'config', 'match_rl.yaml')).value)
        self.world = self.declare_parameter('world', self.cfg['scenario']['world']).value
        self.round_time = float(self.declare_parameter('round_time', 60.0).value)
        self.pause = float(self.declare_parameter('pause', 1.0).value)
        self.min_separation = int(self.declare_parameter('min_separation', 6).value)
        self.max_rounds = int(self.declare_parameter('max_rounds', 0).value)
        self.results_dir = self.declare_parameter('results_dir', '').value

        self.grid = Grid(os.path.join(pkg, 'maps', f'{self.world}.yaml'),
                         match_config.cell_size(self.cfg))
        self.referee = self._new_referee()
        self.round_number = 0
        self.resting = True            # so that the first round also starts in random cells
        self.rest_time = 0.0
        self.wins = []

        for robot in self.cfg['robots']:
            self.create_subscription(Odometry, f'/{robot}/sim_ground_truth_pose',
                                     lambda msg, r=robot: self._on_pose(r, msg), 10)
            self.create_subscription(RobotMetrics, f'/{robot}/metrics',
                                     lambda msg, r=robot: self._on_metrics(r, msg), 10)
        self.pub = self.create_publisher(GameState, '/game/state', 10)
        self.last_time = self._now()
        self.create_timer(PERIOD_S, self._step)
        self.get_logger().info(f'Endless match in {self.world}: {self.referee.seekers} vs '
                               f'{self.referee.hiders}, {self.round_time:.0f} s per round')

    def _now(self) -> float:
        '''
        Current time of the simulation.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Seconds.
        '''
        return self.get_clock().now().nanoseconds * 1e-9

    def _new_referee(self) -> Referee:
        '''
        Referee of a round: capture by cells and no hiding phase, as in the training.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Referee in the waiting phase.
        '''
        rules = self.cfg['rules']
        return Referee(match_config.team(self.cfg, 'seeker'),
                       match_config.team(self.cfg, 'hider'),
                       self.pause, 0.0, self.round_time, rules['capture_radius_m'],
                       self.grid.world_to_cell, rules['capture_radius_cells'])

    def _on_pose(self, robot: str, msg: Odometry) -> None:
        '''
        Send the real position of a robot to the referee.

        Parameters:
        ------------------
        robot: name of the robot.
        msg: pose of the robot in Gazebo.

        Return:
        -----------
        None.
        '''
        self.referee.update_pose(robot, msg.pose.pose.position.x, msg.pose.pose.position.y)

    def _on_metrics(self, robot: str, msg: RobotMetrics) -> None:
        '''
        Send the metrics of a robot to the referee.

        Parameters:
        ------------------
        robot: name of the robot.
        msg: metrics sent by its brain.

        Return:
        -----------
        None.
        '''
        self.referee.update_metrics(robot, metrics_dict(msg))

    def _random_cells(self) -> list[tuple[int, int]]:
        '''
        Choose different free cells for the robots, with the police far from the thieves.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        One (row, column) per robot, first the police and then the thieves.
        '''
        free = [tuple(cell) for cell in np.argwhere(self.grid.obstacles == 0)]
        n_police = len(self.referee.seekers)
        for _ in range(PLACEMENT_TRIES):
            cells = random.sample(free, n_police + len(self.referee.hiders))
            if all(max(abs(p[0] - t[0]), abs(p[1] - t[1])) >= self.min_separation
                   for p in cells[:n_police] for t in cells[n_police:]):
                break
        return cells

    def _teleport(self, robot: str, x: float, y: float) -> None:
        '''
        Move a robot in Gazebo, with a random orientation.

        Parameters:
        ------------------
        robot: name of the robot.
        x: x coordinate in meters.
        y: y coordinate in meters.

        Return:
        -----------
        None.
        '''
        yaw = random.uniform(-math.pi, math.pi)
        request = (f'name: "{robot}" position {{x: {x} y: {y} z: 0.0}} '
                   f'orientation {{z: {math.sin(yaw / 2)} w: {math.cos(yaw / 2)}}}')
        subprocess.run(['gz', 'service', '-s', f'/world/{self.world}/set_pose',
                        '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                        '--timeout', '2000', '--req', request],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)

    def _send_to_jail(self, hider: str) -> None:
        '''
        Take a caught thief out of the map, because the round goes on without it.

        Parameters:
        ------------------
        hider: name of the thief.

        Return:
        -----------
        None.
        '''
        right_edge = self.grid.x_min + self.grid.shape[1] * self.grid.cell_size
        self._teleport(hider, right_edge + JAIL_MARGIN_M,
                       self.grid.y_max - JAIL_TOP_M
                       - JAIL_GAP_M * self.referee.hiders.index(hider))

    def _new_round(self) -> None:
        '''
        Place the robots in random cells and start a round.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        robots = self.referee.seekers + self.referee.hiders
        for robot, cell in zip(robots, self._random_cells()):
            self._teleport(robot, *self.grid.cell_to_world(*cell))
        self.referee = self._new_referee()
        self.resting = False

    def _play(self, dt: float) -> None:
        '''
        Advance the current round.

        Parameters:
        ------------------
        dt: seconds since the last call.

        Return:
        -----------
        None.
        '''
        phase, caught = self.referee.phase, len(self.referee.capture_times)
        self.referee.update(dt)
        if phase == WAITING and self.referee.phase == SEARCHING:
            if any(self.referee.is_caught(h) for h in self.referee.hiders):
                self._new_round()       # a robot did not reach its new place: try again
            else:
                self.round_number += 1
        elif self.referee.finished:
            self._end_round()
        else:
            for hider in list(self.referee.capture_times)[caught:]:
                self._send_to_jail(hider)

    def _step(self) -> None:
        '''
        Advance the match and publish its state.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        now = self._now()
        dt = max(0.0, now - self.last_time)
        self.last_time = now
        if len(self.referee.poses) == len(self.cfg['robots']):
            if not self.resting:
                self._play(dt)
            else:
                self.rest_time += dt
                if self.rest_time >= self.pause:
                    self._new_round()
        self.pub.publish(state_msg(self.referee))

    def _end_round(self) -> None:
        '''
        Show and save the result of the round, and close the node if it was the last one.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        self.resting = True
        self.rest_time = 0.0
        summary = self.referee.summary({
            'sim_mode': 'fast', 'world': self.world, 'localization': 'ground_truth',
            'round': self.round_number, **brain_names(self.cfg)})
        if summary['winner'] == 'seeker':
            self.wins.append(summary['search_time_s'])
        mean_time = sum(self.wins) / len(self.wins) if self.wins else 0.0
        self.get_logger().info(
            f'Round {self.round_number}: {summary["winner"]} wins in '
            f'{summary["search_time_s"]:.1f} s | police {len(self.wins)}/{self.round_number}, '
            f'mean capture time {mean_time:.1f} s')
        if self.results_dir:
            save_match(self.results_dir, summary)
        if 0 < self.max_rounds <= self.round_number:
            self.create_timer(EXIT_DELAY_S, rclpy.try_shutdown)


def main() -> None:
    '''
    Run the node until it is stopped or the rounds end.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    rclpy.init()
    node = EndlessMatchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
