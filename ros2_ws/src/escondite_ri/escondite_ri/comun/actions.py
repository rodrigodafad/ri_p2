import numpy as np

#          0 stay   1 N      2 NE     3 E     4 SE    5 S     6 SW     7 W      8 NW
MOVES = [(0, 0), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
NAMES = ['stay', 'N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']


def is_free(cell: tuple[int, int], obstacles: np.ndarray) -> bool:
    '''
    Check that a cell is inside the map and is not an obstacle.

    Parameters:
    ------------------
    cell: (row, column) to check.
    obstacles: matrix with nonzero values where there is an obstacle.

    Return:
    -----------
    True if the cell is inside the map and free.
    '''
    r, c = cell
    rows, cols = obstacles.shape
    return 0 <= r < rows and 0 <= c < cols and not obstacles[r, c]


def apply_action(cell: tuple[int, int], action: int,
                 obstacles: np.ndarray) -> tuple[int, int]:
    '''
    Cell the action leads to, or the same cell if it leaves the map or hits an obstacle.

    Parameters:
    ------------------
    cell: (row, column) where the agent is.
    action: action from 0 to 8.
    obstacles: matrix with nonzero values where there is an obstacle.

    Return:
    -----------
    (row, column) after the action.
    '''
    dr, dc = MOVES[action]
    target = (cell[0] + dr, cell[1] + dc)
    return target if is_free(target, obstacles) else cell


def action_mask(cell: tuple[int, int], obstacles: np.ndarray) -> np.ndarray:
    '''
    Which of the 9 actions are legal from a cell.

    Parameters:
    ------------------
    cell: (row, column) where the agent is.
    obstacles: matrix with nonzero values where there is an obstacle.

    Return:
    -----------
    Array of 9 booleans, True if the action is legal.
    '''
    return np.array([is_free((cell[0] + dr, cell[1] + dc), obstacles) for dr, dc in MOVES])
