"""Game rules on the grid, the same ones the training environment uses."""

MAX_STEPS = 200        # decision steps per game (~2 s each)
CAPTURE_RADIUS = 1     # in cells: the thief is caught if a police agent is in a neighboring cell


def is_captured(thief_cell: tuple[int, int], police_cells: list[tuple[int, int]],
                radius: int = CAPTURE_RADIUS) -> bool:
    '''
    Check if a thief is caught by any police agent.

    Parameters:
    ------------------
    thief_cell: (row, column) of the thief.
    police_cells: (row, column) of every police agent.
    radius: capture distance in cells (Chebyshev).

    Return:
    -----------
    True if a police agent is within `radius` of the thief.
    '''
    tr, tc = thief_cell
    return any(max(abs(r - tr), abs(c - tc)) <= radius for r, c in police_cells)


def game_over(step: int, free_thieves: int, max_steps: int = MAX_STEPS) -> bool:
    '''
    Check if the game has ended: time is up or no thieves are left.

    Parameters:
    ------------------
    step: current decision step.
    free_thieves: number of thieves not caught yet.
    max_steps: step limit of the game.

    Return:
    -----------
    True if the game is over.
    '''
    return step >= max_steps or free_thieves == 0
