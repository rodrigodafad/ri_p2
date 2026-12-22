"""Decision grid: turns the Nav2 map (.yaml + .pgm) into an obstacle matrix.
"""
import os
import numpy as np
import yaml

CELL_SIZE = 0.5


def read_pgm(path: str) -> np.ndarray:
    '''
    Read a binary .pgm, which is the format written by map_saver.

    Parameters:
    ------------------
    path: path to the .pgm file.

    Return:
    -----------
    Image as a (height, width) uint8 array, with row 0 at the top.
    '''
    with open(path, 'rb') as f:
        data = f.read()
    fields, i = [], 0
    while len(fields) < 4:                      # P5, width, height, max value
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b'#':               # comment until end of line
            i = data.index(b'\n', i)
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        fields.append(data[i:j])
        i = j
    width, height = int(fields[1]), int(fields[2])
    return np.frombuffer(data, np.uint8, width * height, i + 1).reshape(height, width)


class Grid:
    '''
    Obstacle matrix of the map, with the conversions between meters and cells.

    Attributes:
    ------------------
    obstacles: int8 matrix, 1 where the cell is an obstacle and 0 where it is free.
    cell_size: side of a cell in meters.
    x_min: x coordinate (m) of the left edge of column 0.
    y_max: y coordinate (m) of the top edge of row 0.
    '''

    def __init__(self, yaml_path: str, cell_size: float = CELL_SIZE) -> None:
        '''
        Load the map and discretize it into cells.

        Parameters:
        ------------------
        yaml_path: path to the Nav2 map .yaml (the .pgm is read from the same folder).
        cell_size: side of a cell in meters.

        Return:
        -----------
        None.
        '''
        with open(yaml_path) as f:
            info = yaml.safe_load(f)
        image = read_pgm(os.path.join(os.path.dirname(yaml_path), info['image']))
        res = info['resolution']
        height, width = image.shape

        # Everything that is not clearly free (wall or unknown) counts as occupied
        occupancy = image / 255.0 if info.get('negate', 0) else (255 - image) / 255.0
        occupied = occupancy > info['free_thresh']

        # A cell is an obstacle if any of its pixels is occupied. So, in a free cell,
        # the wall is 0.25 m or more from the center, more than the ~0.20 m we require.
        n = round(cell_size / res)                    # pixels per cell side
        rows, cols = height // n, width // n
        blocks = occupied[:rows * n, :cols * n].reshape(rows, n, cols, n)
        self.obstacles = blocks.any(axis=(1, 3)).astype(np.int8)

        self.cell_size = cell_size
        self.x_min = info['origin'][0]
        self.y_max = info['origin'][1] + height * res   # row 0 of the .pgm is the top one

    @property
    def shape(self) -> tuple[int, int]:
        '''
        Size of the grid.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        (rows, columns).
        '''
        return self.obstacles.shape

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        '''
        Cell that contains a point of the world. Points outside the map are clamped
        to the nearest border cell.

        Parameters:
        ------------------
        x: x coordinate in the map frame (m).
        y: y coordinate in the map frame (m).

        Return:
        -----------
        (row, column) of the cell.
        '''
        rows, cols = self.shape
        r = int((self.y_max - y) // self.cell_size)
        c = int((x - self.x_min) // self.cell_size)
        return min(max(r, 0), rows - 1), min(max(c, 0), cols - 1)

    def cell_to_world(self, r: int, c: int) -> tuple[float, float]:
        '''
        Center of a cell in the world.

        Parameters:
        ------------------
        r: row of the cell.
        c: column of the cell.

        Return:
        -----------
        (x, y) of the center of the cell, in meters.
        '''
        return (self.x_min + (c + 0.5) * self.cell_size,
                self.y_max - (r + 0.5) * self.cell_size)
