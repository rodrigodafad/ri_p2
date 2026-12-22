"""Brains of the robots (no ROS): they choose one of the 9 actions of comun/actions.py.

Branch A (the position of the rivals is known): RandomBrain, GreedyBrain, VoronoiBrain and
QLearningBrain. Branch B (perception): UncertaintyBrain for the police and
RemoteOcclusionBrain for the thief.
"""
import math
import pickle
import random

import numpy as np

from escondite_ri.comun import actions
from escondite_ri.comun.agent_state import DistanceMaps, factored_q, free_area, rl_state

Cell = tuple[int, int]

STAY = 0
N_ACTIONS = len(actions.MOVES)
N_NEIGHBORS = N_ACTIONS - 1
DETECTION_AGE_S = 8.0           # older detections are ignored
THREAT_AGE_S = 10.0             # the same, for the thief of branch B
MIN_REPLAN_S = 1.5              # minimum time between two goals when the robot is far


class Observation:
    '''
    What a robot knows when it decides, already in cells.

    Attributes:
    ------------------
    cell: (row, column) of the robot.
    obstacles: matrix with nonzero values where there is an obstacle.
    visits: number of decisions taken from each cell.
    allies: cells of its living allies.
    rivals: cells of the free rivals, real or recently detected.
    last_detection: cell of the last detection, or None.
    detection_age: seconds since the last detection.
    belief: probability of the rival being in each cell, or None.
    '''

    def __init__(self, cell: Cell, obstacles: np.ndarray, visits: np.ndarray,
                 allies: list[Cell] = (), rivals: list[Cell] = (),
                 last_detection: Cell | None = None, detection_age: float = math.inf,
                 belief: np.ndarray | None = None) -> None:
        '''
        Parameters:
        ------------------
        cell: (row, column) of the robot.
        obstacles: matrix with nonzero values where there is an obstacle.
        visits: number of decisions taken from each cell.
        allies: cells of its living allies.
        rivals: cells of the free rivals, real or recently detected.
        last_detection: cell of the last detection, or None.
        detection_age: seconds since the last detection.
        belief: probability of the rival being in each cell, or None.

        Return:
        -----------
        None.
        '''
        self.cell = cell
        self.obstacles = obstacles
        self.visits = visits
        self.allies = list(allies)
        self.rivals = list(rivals)
        self.last_detection = last_detection
        self.detection_age = detection_age
        self.belief = belief

    def moved_to(self, cell: Cell) -> 'Observation':
        '''
        The same observation with the robot in another cell.

        Parameters:
        ------------------
        cell: (row, column) to put the robot in.

        Return:
        -----------
        New observation.
        '''
        return Observation(cell, self.obstacles, self.visits, self.allies, self.rivals,
                           self.last_detection, self.detection_age, self.belief)

    def known_rivals(self, max_age: float = DETECTION_AGE_S) -> list[Cell]:
        '''
        Cells of the rivals, or the last detection if there is none and it is recent.

        Parameters:
        ------------------
        max_age: seconds from which a detection is too old.

        Return:
        -----------
        List of cells (empty if nothing is known).
        '''
        if self.rivals:
            return self.rivals
        if self.last_detection is not None and self.detection_age <= max_age:
            return [self.last_detection]
        return []

    def moves(self) -> list[tuple[int, Cell]]:
        '''
        Legal actions from the cell of the robot.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        List of (action, cell it leads to).
        '''
        mask = actions.action_mask(self.cell, self.obstacles)
        return [(int(a), actions.apply_action(self.cell, int(a), self.obstacles))
                for a in np.flatnonzero(mask)]


def free_neighbors(cell: Cell, obstacles: np.ndarray) -> int:
    '''
    Number of free cells around a free cell.

    Parameters:
    ------------------
    cell: (row, column) of the cell.
    obstacles: matrix with nonzero values where there is an obstacle.

    Return:
    -----------
    From 0 to 8.
    '''
    return int(actions.action_mask(cell, obstacles).sum()) - 1     # without the cell itself


def closest(cell: Cell, targets: list[Cell]) -> Cell:
    '''
    Closest target to a cell in straight line (Chebyshev distance).

    Parameters:
    ------------------
    cell: (row, column) to measure from.
    targets: cells to compare.

    Return:
    -----------
    (row, column) of the closest one.
    '''
    return min(targets, key=lambda t: max(abs(t[0] - cell[0]), abs(t[1] - cell[1])))


class Brain:
    '''
    Common interface of all the brains.

    Attributes:
    ------------------
    role: 'seeker' (police) or 'hider' (thief).
    rng: random generator, to break ties.
    '''

    def __init__(self, role: str) -> None:
        '''
        Parameters:
        ------------------
        role: 'seeker' (police) or 'hider' (thief).

        Return:
        -----------
        None.
        '''
        self.role = role
        self.rng = random.Random()
        self._distances = None

    def decide(self, obs: Observation) -> int:
        '''
        Choose an action.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8.
        '''
        raise NotImplementedError

    def distances(self, obstacles: np.ndarray) -> DistanceMaps:
        '''
        Distance maps of the obstacles, reused while the map is the same.

        Parameters:
        ------------------
        obstacles: matrix with nonzero values where there is an obstacle.

        Return:
        -----------
        Distance maps (see comun/agent_state.py).
        '''
        if self._distances is None or self._distances.obstacles is not obstacles:
            self._distances = DistanceMaps(obstacles)
        return self._distances

    def best_action(self, scores: list[tuple[int, float | tuple]]) -> int:
        '''
        Action with the highest score, at random if there is a tie.

        Parameters:
        ------------------
        scores: list of (action, score).

        Return:
        -----------
        Action from 0 to 8.
        '''
        best = max(score for _, score in scores)
        return self.rng.choice([a for a, score in scores if score == best])


class RandomBrain(Brain):
    '''
    Moves to a random free neighbor. It only stays still if it has none.
    '''

    def decide(self, obs: Observation) -> int:
        '''
        Choose a legal move at random.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8.
        '''
        return self.rng.choice([a for a, _ in obs.moves() if a != STAY] or [STAY])


class GreedyBrain(Brain):
    '''
    Looks only at the real distance to the closest rival: the police reduces it and the thief
    increases it.
    '''

    def decide(self, obs: Observation) -> int:
        '''
        Choose the action with the best distance to the closest rival.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8 (0 if no rival is known).
        '''
        rivals = obs.known_rivals()
        if not rivals:
            return STAY
        distances = self.distances(obs.obstacles)
        if self.role == 'seeker':
            to_rival = -min((distances(r) for r in rivals), key=lambda m: m[obs.cell])
        else:
            to_rival = np.minimum.reduce([distances(r) for r in rivals])
        return self.best_action([(a, to_rival[cell]) for a, cell in obs.moves()])


class VoronoiBrain(Brain):
    '''
    Looks at the free area of the thief, the cells it reaches before any police agent: the
    police shrinks it and the thief makes it bigger. The distance breaks the ties.
    '''

    def decide(self, obs: Observation) -> int:
        '''
        Choose the action with the best free area of the thief.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8 (0 if no rival is known).
        '''
        rivals = obs.known_rivals()
        if not rivals:
            return STAY
        distances = self.distances(obs.obstacles)
        scores = []
        if self.role == 'seeker':
            thief = min((distances(r) for r in rivals), key=lambda m: m[obs.cell])
            allies = [distances(a) for a in obs.allies if a != obs.cell]
            for a, cell in obs.moves():
                police = np.minimum.reduce([distances(cell), *allies])
                scores.append((a, (-free_area(thief, police), -thief[cell])))
        else:
            police = np.minimum.reduce([distances(r) for r in rivals])
            for a, cell in obs.moves():
                scores.append((a, (free_area(distances(cell), police), police[cell])))
        return self.best_action(scores)


class QLearningBrain(Brain):
    '''
    Plays with the Q-table of its role, saved by training/train.ipynb.

    Attributes:
    ------------------
    table: Q-table of the role.
    mode: kind of state the table was trained with (see comun/agent_state.py).
    factored: True if the table has one value per (state, action) code instead of rows of 9.
    epsilon: probability of a random action, to get out of loops.
    '''

    def __init__(self, role: str, model_path: str, epsilon: float = 0.0) -> None:
        '''
        Load the table.

        Parameters:
        ------------------
        role: 'seeker' (police) or 'hider' (thief).
        model_path: path to the .pkl file.
        epsilon: probability of a random action.

        Return:
        -----------
        None.
        '''
        super().__init__(role)
        with open(model_path, 'rb') as f:
            data = pickle.load(f)
        team = 'police' if role == 'seeker' else 'thief'
        self.table = data[team]
        self.mode = data.get('state_mode', 'dist')     # the first models did not save it
        if isinstance(self.mode, dict):
            self.mode = self.mode[team]
        self.factored = data.get('factored', False)
        self.epsilon = epsilon

    def q_values(self, obs: Observation) -> list[tuple[int, float]]:
        '''
        Value of each legal action.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        List of (action, value).
        '''
        state = rl_state(obs.cell, obs.known_rivals(), obs.allies, obs.obstacles,
                         self.distances(obs.obstacles), self.role == 'seeker', self.mode)
        if self.factored:
            q = factored_q(self.table, state)
        else:
            q = self.table.get(state, np.zeros(N_ACTIONS))
        return [(a, float(q[a])) for a, _ in obs.moves()]

    def decide(self, obs: Observation) -> int:
        '''
        Choose the legal action with the highest value, or a random one with probability
        epsilon.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8.
        '''
        if self.rng.random() < self.epsilon:
            return self.rng.choice(obs.moves())[0]
        return self.best_action(self.q_values(obs))


class UncertaintyBrain(Brain):
    '''
    Police of branch B: goes to the last detection or, without one, explores where the belief
    says the thief is more likely to be.
    '''

    WINDOW = 3                    # side of the window where the belief is added up, in cells
    DISTANCE_WEIGHT = 0.15        # penalty per move needed to reach the target
    VISIT_WEIGHT = 0.05           # penalty per visit, up to MAX_VISITS
    MAX_VISITS = 5
    STRAIGHT_WEIGHT = 0.01        # between two equal paths, prefers the straight one

    def exploration_target(self, obs: Observation) -> Cell | None:
        '''
        Cell with more belief around it, taking into account how far it is.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        (row, column), or None if there is no belief or no reachable cell.
        '''
        if obs.belief is None:
            return None
        distance = self.distances(obs.obstacles)(obs.cell)
        from scipy.ndimage import uniform_filter     # only branch B needs scipy
        mass = uniform_filter(obs.belief, size=self.WINDOW, mode='constant')
        reachable = (distance > 0) & (distance < obs.obstacles.size)
        if not reachable.any():
            return None
        score = np.where(reachable, mass / (1.0 + self.DISTANCE_WEIGHT * distance), -1.0)
        row, col = np.unravel_index(np.argmax(score), score.shape)
        return int(row), int(col)

    def decide(self, obs: Observation) -> int:
        '''
        Take one step of the shortest path to the target.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8 (0 if there is no target).
        '''
        rivals = obs.known_rivals()
        target = closest(obs.cell, rivals) if rivals else self.exploration_target(obs)
        if target is None or target == obs.cell:
            return STAY
        to_target = self.distances(obs.obstacles)(target)
        scores = []
        for a, cell in obs.moves():
            if a != STAY:
                visits = min(obs.visits[cell], self.MAX_VISITS)
                scores.append((a, -to_target[cell] - self.VISIT_WEIGHT * visits
                               - self.STRAIGHT_WEIGHT * math.dist(cell, target)))
        return max(scores, key=lambda s: s[1], default=(STAY, 0.0))[0]


class RemoteOcclusionBrain(Brain):
    '''
    Thief of branch B: looks for places far from the threat and next to boxes and walls.
    '''

    COVER_WEIGHT = 2.5      # value of having all the neighbors occupied, in cells of distance
    STAY_BONUS = 0.25       # so that it stays still once it has found a good place

    def decide(self, obs: Observation) -> int:
        '''
        Choose the neighbor with the best mix of distance and cover.

        Parameters:
        ------------------
        obs: what the robot knows.

        Return:
        -----------
        Action from 0 to 8.
        '''
        rows, cols = obs.obstacles.shape
        rivals = obs.known_rivals(THREAT_AGE_S)
        # Without detections, the threat is the center of the arena, the most visible place
        threat = closest(obs.cell, rivals) if rivals else ((rows - 1) / 2, (cols - 1) / 2)
        scores = []
        for a, cell in obs.moves():
            cover = 1.0 - free_neighbors(cell, obs.obstacles) / N_NEIGHBORS
            scores.append((a, math.dist(cell, threat) + self.COVER_WEIGHT * cover
                           + (self.STAY_BONUS if a == STAY else 0.0)))
        return max(scores, key=lambda s: s[1])[0]


BRAINS = {
    'random': RandomBrain,
    'greedy': GreedyBrain,
    'voronoi': VoronoiBrain,
    'uncertainty': UncertaintyBrain,
    'remote_occlusion': RemoteOcclusionBrain,
}


def create_brain(name: str, role: str, rl_model: str = '', epsilon: float = 0.0) -> Brain:
    '''
    Create the brain of a robot.

    Parameters:
    ------------------
    name: 'rl' or one of BRAINS.
    role: 'seeker' (police) or 'hider' (thief).
    rl_model: path to the .pkl file, for 'rl'.
    epsilon: probability of a random action, for 'rl'.

    Return:
    -----------
    Brain ready to decide.
    '''
    if name == 'rl':
        return QLearningBrain(role, rl_model, epsilon)
    if name not in BRAINS:
        raise ValueError(f'Unknown brain {name!r}; use rl, {", ".join(BRAINS)}')
    return BRAINS[name](role)


def should_replace_goal(goal_cell: Cell | None, new_cell: Cell, distance_left: float,
                        preemption_distance: float, new_detection: bool,
                        goal_age: float) -> bool:
    '''
    Decide if a new goal is sent to Nav2 now, so that the robot links cells without stopping
    and without changing its mind all the time.

    Parameters:
    ------------------
    goal_cell: cell of the current goal, or None if there is none.
    new_cell: cell chosen now.
    distance_left: meters left to the current goal.
    preemption_distance: meters at which the next goal can be sent.
    new_detection: True if the rival has just been detected.
    goal_age: seconds since the current goal was sent.

    Return:
    -----------
    True if the new goal has to be sent.
    '''
    if goal_cell is None:
        return True
    if new_cell == goal_cell:
        return False
    return (distance_left <= preemption_distance or new_detection
            or goal_age >= MIN_REPLAN_S)


def policy_field(brain: Brain, obs: Observation) -> tuple[np.ndarray, np.ndarray] | None:
    '''
    What a brain would do from each free cell, to show it in RViz2.

    Parameters:
    ------------------
    brain: brain of the robot.
    obs: what the robot knows.

    Return:
    -----------
    (utility, action) matrices, or None if the brain has nothing to show. The utility is the Q
    value, the belief (police of branch B) or the free neighbors (thief of branch B).
    '''
    if not isinstance(brain, (QLearningBrain, UncertaintyBrain, RemoteOcclusionBrain)):
        return None
    utility = np.zeros(obs.obstacles.shape)
    policy = np.zeros(obs.obstacles.shape, np.int8)
    for cell in map(tuple, np.argwhere(obs.obstacles == 0).tolist()):
        there = obs.moved_to(cell)
        if isinstance(brain, QLearningBrain):
            policy[cell], utility[cell] = max(brain.q_values(there), key=lambda q: q[1])
            continue
        policy[cell] = brain.decide(there)
        target = actions.apply_action(cell, int(policy[cell]), obs.obstacles)
        if isinstance(brain, UncertaintyBrain) and obs.belief is not None:
            utility[cell] = obs.belief[target]
        else:
            utility[cell] = free_neighbors(target, obs.obstacles) / N_NEIGHBORS
    return utility, policy
