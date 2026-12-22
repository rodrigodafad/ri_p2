
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'

# Distance given to cells that cannot be reached (and to obstacles)
FAR = 30000
KINDS = ['empty', 'boxes', 'pillars', 'walls', 'mixed']
MOVES = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def _boxes(obs: np.ndarray, rng: random.Random, density: float) -> None:
    '''
    Add rectangles (like the boxes of the Gazebo arena) until the obstacle density is reached.

    Parameters:
    ------------------
    obs: H x W obstacle matrix, modified in place.
    rng: Random generator.
    density: Fraction of obstacle cells to reach.
    '''
    H, W = obs.shape
    while obs.mean() < density:
        h, w = rng.randint(1, max(1, H // 5)), rng.randint(1, max(1, W // 5))
        r, c = rng.randint(0, H - h), rng.randint(0, W - w)
        obs[r:r + h, c:c + w] = 1


def _pillars(obs: np.ndarray, rng: random.Random, density: float) -> None:
    '''
    Add small 1x1 or 2x2 obstacles until the obstacle density is reached.

    Parameters:
    ------------------
    obs: H x W obstacle matrix, modified in place.
    rng: Random generator.
    density: Fraction of obstacle cells to reach.
    '''
    H, W = obs.shape
    while obs.mean() < density:
        s = rng.choice([1, 1, 2])
        r, c = rng.randint(0, H - s), rng.randint(0, W - s)
        obs[r:r + s, c:c + s] = 1


def _walls(obs: np.ndarray, rng: random.Random, density: float) -> None:
    '''
    Add straight walls, each with a gap, until the obstacle density is reached.

    Parameters:
    ------------------
    obs: H x W obstacle matrix, modified in place.
    rng: Random generator.
    density: Fraction of obstacle cells to reach.
    '''
    H, W = obs.shape
    while obs.mean() < density:
        if rng.random() < 0.5:      # horizontal wall with a gap
            r = rng.randint(1, H - 2)
            c0, c1 = sorted(rng.sample(range(W), 2))
            obs[r, c0:c1 + 1] = 1
            gap = rng.randint(c0, c1)
            obs[r, gap:gap + rng.randint(2, 3)] = 0
        else:                       # vertical wall with a gap
            c = rng.randint(1, W - 2)
            r0, r1 = sorted(rng.sample(range(H), 2))
            obs[r0:r1 + 1, c] = 1
            gap = rng.randint(r0, r1)
            obs[gap:gap + rng.randint(2, 3), c] = 0


def _keep_largest_region(obs: np.ndarray) -> np.ndarray:
    '''
    Turn into obstacle every free cell that is not in the biggest connected free region.

    Parameters:
    ------------------
    obs: H x W obstacle matrix.

    Return:
    -----------
    New matrix where all the free cells are connected.
    '''
    H, W = obs.shape
    label = np.zeros((H, W), dtype=np.int32)
    sizes = [0]
    for r0 in range(H):
        for c0 in range(W):
            if obs[r0, c0] or label[r0, c0]:
                continue
            k = len(sizes)
            label[r0, c0] = k
            stack, n = [(r0, c0)], 0
            while stack:
                r, c = stack.pop()
                n += 1
                for dr, dc in MOVES:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < H and 0 <= nc < W and not obs[nr, nc] and not label[nr, nc]:
                        label[nr, nc] = k
                        stack.append((nr, nc))
            sizes.append(n)
    best = int(np.argmax(sizes))
    return (label != best).astype(np.int8)


def random_map(seed: int, size: tuple[int, int] = (10, 40), kind: str | None = None,
               density: float | None = None) -> np.ndarray:
    '''
    Generate a random map with a single connected free region.

    Parameters:
    ------------------
    seed: Random seed (the same seed always gives the same map).
    size: Smallest and largest number of rows and columns.
    kind: One of KINDS, or None to draw one.
    density: Target fraction of obstacle cells, or None to draw one between 0.05 and 0.35.

    Return:
    -----------
    H x W matrix, 1 where there is an obstacle.
    '''
    rng = random.Random(seed)
    H, W = rng.randint(*size), rng.randint(*size)
    kind = kind or rng.choice(KINDS)
    density = rng.uniform(0.05, 0.35) if density is None else density
    obs = np.zeros((H, W), dtype=np.int8)
    if kind == 'boxes':
        _boxes(obs, rng, density)
    elif kind == 'pillars':
        _pillars(obs, rng, density)
    elif kind == 'walls':
        _walls(obs, rng, density)
    elif kind == 'mixed':
        _walls(obs, rng, density / 3)
        _boxes(obs, rng, 2 * density / 3)
        _pillars(obs, rng, density)
    return _keep_largest_region(obs)


def all_distances(obstacles: np.ndarray, chunk: int = 256) -> np.ndarray:
    '''
    Real distance (8 moves, around obstacles) between every pair of cells.

    Runs the BFS of many start cells at the same time: each step grows every frontier by
    one cell in the 8 directions with numpy.

    Parameters:
    ------------------
    obstacles: H x W matrix, nonzero where there is an obstacle.
    chunk: Start cells processed together (more is faster but uses more memory).

    Return:
    -----------
    (H * W) x (H * W) int16 matrix; row i is the distance map of cell i = r * W + c.
    Obstacles and cells that cannot be reached get FAR.
    '''
    H, W = obstacles.shape
    free = ~obstacles.astype(bool)
    out = np.full((H * W, H * W), FAR, dtype=np.int16)
    sources = np.flatnonzero(free.ravel())
    for i in range(0, len(sources), chunk):
        src = sources[i:i + chunk]
        S = len(src)
        frontier = np.zeros((S, H, W), dtype=bool)
        frontier[np.arange(S), src // W, src % W] = True
        seen = frontier.copy()
        dist = np.full((S, H, W), FAR, dtype=np.int16)
        k = 0
        while frontier.any():
            dist[frontier] = k
            grown = np.zeros_like(frontier)
            grown[:, 1:, :] |= frontier[:, :-1, :]
            grown[:, :-1, :] |= frontier[:, 1:, :]
            grown[:, :, 1:] |= frontier[:, :, :-1]
            grown[:, :, :-1] |= frontier[:, :, 1:]
            grown[:, 1:, 1:] |= frontier[:, :-1, :-1]
            grown[:, 1:, :-1] |= frontier[:, :-1, 1:]
            grown[:, :-1, 1:] |= frontier[:, 1:, :-1]
            grown[:, :-1, :-1] |= frontier[:, 1:, 1:]
            frontier = grown & free & ~seen
            seen |= frontier
            k += 1
        out[src] = dist.reshape(S, H * W)
    return out


class AllDistances:
    '''
    Same interface as agent_state.DistanceMaps, but reading a precomputed matrix.
    '''

    def __init__(self, obstacles: np.ndarray, matrix: np.ndarray) -> None:
        '''
        Parameters:
        ------------------
        obstacles: H x W matrix, nonzero where there is an obstacle.
        matrix: Output of all_distances for these obstacles.
        '''
        self.obstacles = obstacles
        self.H, self.W = obstacles.shape
        self.matrix = matrix

    def __call__(self, target: tuple[int, int]) -> np.ndarray:
        '''
        Distance map of `target` (H x W).

        Parameters:
        ------------------
target: (row, column) of the destination.

        Return:
        -----------
H x W matrix of moves to reach `target`.
        '''
        return self.matrix[int(target[0]) * self.W + int(target[1])].reshape(self.H, self.W)

    def between(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        '''
        Moves from cell `a` to cell `b`.

        Parameters:
        ------------------
a: start cell.
        b: destination cell.

        Return:
        -----------
Number of moves.
        '''
        return int(self.matrix[a[0] * self.W + a[1], b[0] * self.W + b[1]])


def build_pool(name: str, seeds: range, size: tuple[int, int] = (10, 40)) -> None:
    '''
    Generate maps and their distances and save them in cache/<name>/ (skips the ones done).

    Parameters:
    ------------------
    name: Name of the pool (folder of cache/).
    seeds: Seeds of the maps to generate, one map per seed.
    size: (smallest, largest) side of a map in cells.
    '''
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        path = folder / f'{seed}_dist.npy'
        if path.exists():
            continue
        obs = random_map(seed, size)
        np.save(folder / f'{seed}_obs.npy', obs)
        np.save(path, all_distances(obs))


def save_fixed_map(name: str, map_name: str, obstacles: np.ndarray) -> None:
    '''
    Save a given map (for example a Gazebo one) and its distances in cache/<name>/.

    Parameters:
    ------------------
    name: Name of the pool (folder of cache/).
    map_name: Name of the map inside the pool.
    obstacles: H x W obstacle matrix.
    '''
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f'{map_name}_obs.npy', obstacles.astype(np.int8))
    np.save(folder / f'{map_name}_dist.npy', all_distances(obstacles))


def load_pool(name: str) -> list[tuple[str, np.ndarray, AllDistances]]:
    '''
    Maps of cache/<name>/ as (map name, obstacles, distances). The distance matrices are
    memory-mapped, so several processes share them without copying.

    Parameters:
    ------------------
    name: Name of the pool (folder of cache/).

    Return:
    -----------
    List of (map name, obstacle matrix, distances).
    '''
    folder = CACHE / name
    pool = []
    for path in sorted(folder.glob('*_obs.npy')):
        key = path.name[:-len('_obs.npy')]
        obs = np.load(path)
        dist = np.load(folder / f'{key}_dist.npy', mmap_mode='r')
        pool.append((key, obs, AllDistances(obs, dist)))
    return pool
