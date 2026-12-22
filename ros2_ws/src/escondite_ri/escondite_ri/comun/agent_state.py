from collections import deque
import numpy as np
from escondite_ri.comun.actions import MOVES

Cell = tuple[int, int]

# Distances above this value are all seen as "far"
MAX_DISTANCE = 8
# Distance to the nearest ally is given as 1, 2 or 3 (= three or more)
ALLY_CLIP = 3
# In 'risk' mode, distances from the destination to a rival above this are all the same
RISK_CLIP = 3
# Default kind of action codes (the tables save which one they were trained with)
STATE_MODE = 'both'


def distance_map(obstacles: np.ndarray, target: Cell) -> np.ndarray:
    '''
    Moves needed to reach target from every cell, going around obstacles.

    Parameters:
    ------------------
    obstacles: H x W matrix, nonzero where there is an obstacle.
    target: (row, col) of the destination.

    Return:
    -----------
    H x W integer matrix. Cells that cannot reach `target` (or obstacles) get H * W.
    '''
    H, W = obstacles.shape
    far = H * W
    dist = np.full((H, W), far, dtype=np.int32)
    dist[target] = 0
    queue = deque([target])
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES[1:]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not obstacles[nr, nc] and dist[nr, nc] == far:
                dist[nr, nc] = dist[r, c] + 1
                queue.append((nr, nc))
    return dist


class DistanceMaps:
    '''
    Distance maps of one obstacle matrix, computed the first time they are asked and cached.

    The map does not change during a game, so each cell's BFS is done only once.
    '''

    def __init__(self, obstacles: np.ndarray) -> None:
        '''
        Parameters:
        ------------------
        obstacles: H x W matrix, nonzero where there is an obstacle.
        '''
        self.obstacles = obstacles
        self.cache = {}

    def __call__(self, target: Cell) -> np.ndarray:
        '''
        Distance map to `target`.

        Parameters:
        ------------------
        target: (row, col) of the destination.

        Return:
        -----------
        H x W matrix of moves to reach `target`.
        '''
        target = (int(target[0]), int(target[1]))
        if target not in self.cache:
            self.cache[target] = distance_map(self.obstacles, target)
        return self.cache[target]

    def between(self, a: Cell, b: Cell) -> int:
        '''
        Moves from cell `a` to cell `b`.

        Parameters:
        ------------------
        a: Start cell.
        b: Destination cell.

        Return:
        -----------
        Number of moves (H * W if `b` cannot be reached).
        '''
        return int(self(b)[a])


def ally_code(cell: Cell, allies: list[Cell]) -> int | None:
    '''
    How far the nearest ally is (Chebyshev distance), capped at ALLY_CLIP.

    Parameters:
    ------------------
    cell: Cell of the agent.
    allies: Cells of its living allies.

    Return:
    -----------
    1 .. ALLY_CLIP, or None if it has no ally.
    '''
    if not allies:
        return None
    r, c = cell
    return min(ALLY_CLIP, min(max(abs(a - r), abs(b - c)) for a, b in allies))


def free_area(thief_map: np.ndarray, police_min: np.ndarray) -> int:
    '''
    Cells the thief reaches before every police agent.

    Parameters:
    ------------------
    thief_map: Distance map of the thief's cell.
    police_min: Smallest distance from any police agent, cell by cell.

    Return:
    -----------
    Size of the thief's free area.
    '''
    return int(np.count_nonzero(thief_map < police_min))


def _area_effects(cell: Cell, dests: list[Cell | None], rivals: list[Cell],
                  allies: list[Cell], police: bool, distances: DistanceMaps,
                  rank: bool = False) -> list[int | None]:
    '''
    Effect of every action on the free area of the thief that matters (sign of the change).

    For a thief, its own area against all the police. For a police agent, the area of the
    nearest thief against its whole team.

    Parameters:
    ------------------
    cell: cell of the agent.
    dests: cell each of the 9 actions leads to (None if blocked).
    rivals: cells of the rivals.
    allies: cells of the allies.
    police: True for a police agent, False for a thief.
    distances: distance maps of the obstacle matrix.
    rank: if True, mark the best moves with 2 (see the 'rank' mode).

    Return:
    -----------
    One value per action: -1 smaller, 0 same, +1 bigger (2 for the best ones in rank mode),
    or None if the action is blocked.
    '''
    if police:
        team = [cell] + list(allies)
        thief = min(rivals, key=lambda p: distances(p)[cell])
        thief_map = distances(thief)
        others = [distances(p) for p in team[1:]]
        others_min = np.minimum.reduce(others) if others else None

        def area(dest):
            mine = distances(dest)
            return free_area(thief_map, mine if others_min is None
                             else np.minimum(mine, others_min))
    else:
        police_min = np.minimum.reduce([distances(p) for p in rivals])

        def area(dest):
            return free_area(distances(dest), police_min)

    now = area(cell)
    areas = [None if d is None else area(d) for d in dests]
    effects = [None if a is None else int(np.sign(a - now)) for a in areas]
    if rank:
        # 2 marks the best moves for this agent (largest area for a thief, smallest for
        # a police agent) when they improve on staying
        legal = [a for a in areas if a is not None]
        best = min(legal) if police else max(legal)
        better = best < now if police else best > now
        effects = [2 if a is not None and better and a == best else e
                   for a, e in zip(areas, effects)]
    return effects


def rl_state(cell: Cell, rivals: list[Cell], allies: list[Cell], obstacles: np.ndarray,
             distances: DistanceMaps, police: bool, mode: str = STATE_MODE) -> tuple:
    '''
    State of an agent for the Q-tables.

    Parameters:
    ------------------
    cell: Cell of the agent.
    rivals: Cells of the living (or detected) rivals.
    allies: Cells of the living allies.
    obstacles: H x W matrix, nonzero where there is an obstacle.
    distances: Distance maps of `obstacles` (reuse the same object during the game). Anything
        that returns the H x W distance map of a cell when called works.
    police: True for a police agent, False for a thief.
    mode: 'dist', 'area', 'both', 'risk' or 'rank' (see the module docstring).

    Return:
    -----------
    (distance to the nearest rival capped at MAX_DISTANCE or None if there is no rival,
    tuple of 9 action codes, distance code of the nearest ally).
    '''
    H, W = obstacles.shape
    r, c = cell
    dests = []
    for dr, dc in MOVES:
        nr, nc = r + dr, c + dc
        ok = 0 <= nr < H and 0 <= nc < W and not obstacles[nr, nc]
        dests.append((nr, nc) if ok else None)
    ally = ally_code(cell, allies)

    rivals = [p for p in rivals if 0 <= p[0] < H and 0 <= p[1] < W]
    if not rivals:
        # No rival known: only which actions are blocked
        return None, tuple(None if d is None else 0 for d in dests), ally

    # Nearest rival by real distance, and the effect of each action on that distance
    dmap = min((distances(p) for p in rivals), key=lambda m: m[cell])
    d = int(dmap[cell])
    dist_eff = [None if q is None else int(np.sign(int(dmap[q]) - d)) for q in dests]

    if mode == 'dist':
        codes = dist_eff
    else:
        area_eff = _area_effects(cell, dests, rivals, allies, police, distances, mode == 'rank')
        if mode == 'area':
            codes = area_eff
        elif mode == 'both':
            codes = [None if a is None else 3 * (a + 1) + (b + 1)
                     for a, b in zip(area_eff, dist_eff)]
        else:
            # 'risk' and 'rank': also how close the destination is to any rival
            maps = [distances(p) for p in rivals]
            codes = [None if q is None else
                     (a, b, min(RISK_CLIP, min(int(m[q]) for m in maps)))
                     for q, a, b in zip(dests, area_eff, dist_eff)]
    return min(d, MAX_DISTANCE), tuple(codes), ally


def action_key(state: tuple, action: int) -> tuple | None:
    '''
    Entry of a factored table for one action in one state (see the module docstring).

    Parameters:
    ------------------
    state: Output of rl_state.
    action: Action 0..8.

    Return:
    -----------
    (distance, ally code, number of free neighbours, code of the action), or None if the
    action is blocked.
    '''
    d, codes, ally = state
    if codes[action] is None:
        return None
    free = sum(c is not None for c in codes[1:])
    return d, ally, free, codes[action]


def factored_q(table: dict, state: tuple) -> np.ndarray:
    '''
    Q of the 9 actions from a factored table (0 for unknown entries and blocked actions).

    Parameters:
    ------------------
    table: {action_key: value}.
    state: Output of rl_state.

    Return:
    -----------
    9 values.
    '''
    keys = [action_key(state, a) for a in range(len(state[1]))]
    return np.array([0.0 if k is None else table.get(k, 0.0) for k in keys])
