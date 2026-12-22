"""Cost map of each role (no ROS).

From the Nav2 map (.yaml + .pgm) it computes a grid of costs 0..max_cost that Nav2 adds to
the global costmap with a StaticLayer ('role_layer'):

  seeker: cheap in open areas, where it sees more, and expensive next to obstacles.
  hider:  cheap next to boxes and walls (cover) and expensive in open areas and in the
          center of the arena, which is the most visible place.
"""
import os

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

from escondite_ri.comun.grid import read_pgm
from escondite_ri.match_config import ROLES

# Values of an OccupancyGrid. Free cells go from 0 to max_cost, always below OCCUPIED, so
# the layer never turns a free cell into a lethal one
UNKNOWN = -1
OCCUPIED = 100

# States of a pixel of the map (besides UNKNOWN)
FREE = 0
WALL = 1


def load_map(yaml_path: str) -> tuple[np.ndarray, dict]:
    '''
    Load a Nav2 map and classify its pixels.

    Parameters:
    ------------------
    yaml_path: path to the map .yaml (the .pgm is read from the same folder).

    Return:
    -----------
    (state, info): int8 matrix with FREE, WALL or UNKNOWN in the order of the .pgm (row 0 at
    the top), and the content of the .yaml.
    '''
    with open(yaml_path) as f:
        info = yaml.safe_load(f)
    image = read_pgm(os.path.join(os.path.dirname(yaml_path), info['image']))
    occupancy = image / 255.0 if info.get('negate', 0) else (255 - image) / 255.0
    state = np.full(image.shape, UNKNOWN, np.int8)
    state[occupancy > info['occupied_thresh']] = WALL
    state[occupancy < info['free_thresh']] = FREE
    return state, info


def center_closeness(free: np.ndarray) -> np.ndarray:
    '''
    How close each pixel is to the center of the free area.

    Parameters:
    ------------------
    free: boolean matrix, True where the map is free.

    Return:
    -----------
    Matrix with 1 in the center and 0 in the farthest free pixel.
    '''
    rows, cols = np.nonzero(free)
    all_rows, all_cols = np.indices(free.shape)
    distance = np.hypot(all_rows - rows.mean(), all_cols - cols.mean())
    return 1.0 - distance / max(distance[free].max(), 1.0)


def role_costs(state: np.ndarray, resolution: float, role: str, max_cost: int = 80,
               near_m: float = 0.35, far_m: float = 1.5,
               center_weight: float = 0.4) -> np.ndarray:
    '''
    Costs of a role over the whole map.

    Parameters:
    ------------------
    state: matrix given by load_map.
    resolution: side of a pixel in meters.
    role: 'seeker' or 'hider'.
    max_cost: cost of the worst free pixel for the role.
    near_m: distance to an obstacle (m) up to which a pixel counts as covered.
    far_m: distance to an obstacle (m) from which a pixel counts as fully open.
    center_weight: share of the hider's cost that comes from being near the center.

    Return:
    -----------
    int8 matrix of costs, in the order of the .pgm.
    '''
    if role not in ROLES:
        raise ValueError(f'role must be seeker or hider, not {role!r}')
    free = state == FREE
    distance = distance_transform_edt(free) * resolution    # m to the nearest obstacle
    openness = np.clip((distance - near_m) / (far_m - near_m), 0.0, 1.0)

    if role == 'seeker':
        cost = 1.0 - openness
    else:
        cost = (1.0 - center_weight) * openness + center_weight * center_closeness(free)

    costs = np.full(state.shape, UNKNOWN, np.int8)
    costs[state == WALL] = OCCUPIED
    costs[free] = np.rint(np.clip(cost[free], 0.0, 1.0) * max_cost).astype(np.int8)
    return costs


def to_occupancy_data(matrix: np.ndarray) -> list[int]:
    '''
    Turn a matrix into the data of an OccupancyGrid, where row 0 is the one at the bottom.

    Parameters:
    ------------------
    matrix: matrix with row 0 at the top.

    Return:
    -----------
    Flat list of values.
    '''
    return np.flipud(matrix).ravel().tolist()
