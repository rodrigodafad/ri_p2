"""Bayesian belief map over the grid and line of sight (no ROS)."""
import math

import numpy as np

from escondite_ri.comun.actions import MOVES, is_free
from escondite_ri.geometry import normalize_angle

Cell = tuple[int, int]

MISS_FACTOR = 0.05          # factor of a cell that is seen without detecting the rival
DETECTION_SIGMA = 1.2       # standard deviation of a detection, in cells
MIN_LIKELIHOOD = 1e-3       # likelihood of the cells far from the detection
EPSILON = 1e-12             # below this value a probability counts as zero


def line_of_sight(start: Cell, end: Cell, obstacles: np.ndarray) -> bool:
    '''
    Check with Bresenham's algorithm that no obstacle is between two cells.

    Parameters:
    ------------------
    start: (row, column) of the observer, which is not checked.
    end: (row, column) of the observed cell.
    obstacles: matrix with nonzero values where there is an obstacle.

    Return:
    -----------
    True if the segment does not cross any obstacle.
    '''
    r, c = start
    dr, dc = abs(end[0] - r), abs(end[1] - c)
    step_r = 1 if r < end[0] else -1
    step_c = 1 if c < end[1] else -1
    error = dr - dc
    while (r, c) != tuple(end):
        doubled = 2 * error
        if doubled > -dc:
            error -= dc
            r += step_r
        if doubled < dr:
            error += dr
            c += step_c
        if not is_free((r, c), obstacles):
            return False
    return True


def visible_cells(cell: Cell, yaw: float, obstacles: np.ndarray, cell_size: float,
                  fov: float, max_range: float) -> list[Cell]:
    '''
    Free cells inside the field of view of the camera and not hidden by an obstacle.

    Parameters:
    ------------------
    cell: (row, column) of the observer.
    yaw: orientation of the observer in radians.
    obstacles: matrix with nonzero values where there is an obstacle.
    cell_size: side of a cell in meters.
    fov: horizontal field of view in radians.
    max_range: range of the camera in meters.

    Return:
    -----------
    List of (row, column), including the cell of the observer.
    '''
    visible = []
    for r, c in np.argwhere(obstacles == 0).tolist():
        dx = (c - cell[1]) * cell_size
        dy = (cell[0] - r) * cell_size       # row 0 is the top one, with the largest y
        in_range = math.hypot(dx, dy) <= max_range
        in_fov = abs(normalize_angle(math.atan2(dy, dx) - yaw)) <= fov / 2.0
        if (r, c) == tuple(cell) or (
                in_range and in_fov and line_of_sight(cell, (r, c), obstacles)):
            visible.append((r, c))
    return visible


class BeliefFilter:
    '''
    Probability of the rival being in each free cell.

    Attributes:
    ------------------
    obstacles: matrix with nonzero values where there is an obstacle.
    free: boolean matrix, True where the cell is free.
    n_free: number of free cells.
    belief: matrix of probabilities, which adds up to 1.
    '''

    def __init__(self, obstacles: np.ndarray) -> None:
        '''
        Start with the same probability in all the free cells.

        Parameters:
        ------------------
        obstacles: matrix with nonzero values where there is an obstacle.

        Return:
        -----------
        None.
        '''
        self.obstacles = obstacles
        self.free = obstacles == 0
        self.n_free = int(np.count_nonzero(self.free))
        self.belief = self.free / max(1, self.n_free)

    def _normalize(self) -> None:
        '''
        Make the belief add up to 1, going back to the uniform one if nothing is left.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        total = float(self.belief.sum())
        if total <= EPSILON:
            self.belief = self.free / max(1, self.n_free)
        else:
            self.belief = self.belief / total

    def predict(self, diffusion: float) -> None:
        '''
        Spread part of the probability of each cell among its free neighbors, because the
        rival may have moved.

        Parameters:
        ------------------
        diffusion: fraction (0 to 1) of the probability that leaves each cell.

        Return:
        -----------
        None.
        '''
        new = (1.0 - diffusion) * self.belief
        for r, c in np.argwhere(self.belief > 0.0).tolist():
            neighbors = [(r + dr, c + dc) for dr, dc in MOVES[1:]
                         if is_free((r + dr, c + dc), self.obstacles)]
            spread = diffusion * self.belief[r, c]
            for neighbor in neighbors:
                new[neighbor] += spread / len(neighbors)
            if not neighbors:
                new[r, c] += spread
        self.belief = new
        self._normalize()

    def update(self, cell: Cell, yaw: float, detections: list[Cell], cell_size: float,
               fov: float, max_range: float) -> None:
        '''
        Correct the belief with what the camera sees.

        Parameters:
        ------------------
        cell: (row, column) of the observer.
        yaw: orientation of the observer in radians.
        detections: cells where a rival has been detected.
        cell_size: side of a cell in meters.
        fov: horizontal field of view in radians.
        max_range: range of the camera in meters.

        Return:
        -----------
        None.
        '''
        # Cells seen without a detection lose probability; the hidden ones keep it
        for seen in visible_cells(cell, yaw, self.obstacles, cell_size, fov, max_range):
            if seen not in detections:
                self.belief[seen] *= MISS_FACTOR

        if detections:
            rows, cols = np.indices(self.obstacles.shape)
            likelihood = np.full(self.obstacles.shape, MIN_LIKELIHOOD)
            for r, c in detections:
                squared = (rows - r) ** 2 + (cols - c) ** 2
                likelihood = np.maximum(likelihood,
                                        np.exp(-squared / (2.0 * DETECTION_SIGMA ** 2)))
            self.belief = self.belief * likelihood
        self._normalize()

    def entropy(self) -> float:
        '''
        Uncertainty about the position of the rival (Shannon entropy).

        Parameters:
        ------------------
        None.

        Return:
        -----------
        Entropy in bits.
        '''
        p = self.belief[self.belief > EPSILON]
        return float(-np.sum(p * np.log2(p)))
