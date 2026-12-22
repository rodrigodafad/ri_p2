"""Reading of config/match*.yaml, shared by the launch files and the nodes (no ROS)."""
import yaml

COLORS = {                      # RGBA of the band of each robot
    'blue': (0.0, 0.2, 1.0, 1.0),
    'red': (1.0, 0.0, 0.0, 1.0),
}
ROLES = ('seeker', 'hider')


def load_config(path: str) -> dict:
    '''
    Load the configuration of a match.

    Parameters:
    ------------------
    path: path to the match*.yaml file.

    Return:
    -----------
    Content of the file.
    '''
    with open(path) as f:
        return yaml.safe_load(f)


def role_of(name: str) -> str:
    '''
    Role of a robot, taken from the prefix of its name.

    Parameters:
    ------------------
    name: name of the robot (seeker_0, hider_1...).

    Return:
    -----------
    'seeker' (police) or 'hider' (thief).
    '''
    for role in ROLES:
        if name.startswith(role):
            return role
    raise ValueError(f'{name}: the name must start with seeker_ or hider_')


def list_robots(cfg: dict) -> list[tuple]:
    '''
    Robots of the match, in the order of the YAML.

    Parameters:
    ------------------
    cfg: configuration of the match.

    Return:
    -----------
    List of (name, role, x, y, yaw, rgba), with the initial pose in meters and radians.
    '''
    robots = []
    for name, robot in cfg['robots'].items():
        x, y, yaw = (float(v) for v in robot['initial_pose'])
        robots.append((name, role_of(name), x, y, yaw, COLORS[robot.get('color', 'blue')]))
    return robots


def team(cfg: dict, role: str) -> list[str]:
    '''
    Names of the robots with a role.

    Parameters:
    ------------------
    cfg: configuration of the match.
    role: 'seeker' or 'hider'.

    Return:
    -----------
    Names in the order of the YAML.
    '''
    return [name for name in cfg['robots'] if role_of(name) == role]


def cell_size(cfg: dict) -> float:
    '''
    Side of a cell of the decision grid.

    Parameters:
    ------------------
    cfg: configuration of the match.

    Return:
    -----------
    Side in meters.
    '''
    return float(cfg['scenario']['arena_size_m']) / float(cfg['scenario']['cells'])
