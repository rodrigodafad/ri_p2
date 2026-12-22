import copy
import csv
import pickle
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable
from escondite_ri.comun.grid import Grid
import numpy as np

from environment import Environment
from escondite_ri.comun.agent_state import (  # environment.py put it on the path
    STATE_MODE, action_key, factored_q, rl_state)

# Types used in the hints
Cell = tuple[int, int]
State = tuple
Policy = Callable[[Environment, str], int]

# training/ folder and repository root
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Folder where the trained tables and networks are saved
WEIGHTS = HERE / 'weights'

# Number of action
N_ACTIONS = 9


def load_map(name: str) -> np.ndarray:
    '''
    Obstacle matrix of one of the robots' Nav2 maps.

    It uses Grid, the same class the robots use, so the cells are exactly the same.
    The Nav2 map is 20x20 cells because it has a ring of wall around the 9x9 m arena;
    that ring is removed to get the 18x18 grid the agents are trained on.

    Parameters:
    ------------------
    name: 'vacio' or 'cajas'.

    Return:
    -----------
    18 x 18 matrix, 1 where there is an obstacle.
    '''

    grid = Grid(str(ROOT / 'ros2_ws' / 'src' / 'escondite_ri' / 'maps' / f'arena_9x9_{name}.yaml'))
    return grid.obstacles[1:-1, 1:-1]


# ---------------------------------------------------------------- tabular state

def get_state(env: Environment, aid: str, mode: str = STATE_MODE) -> State:
    '''
    State of an agent for the Q-tables (see comun/agent_state.py, the robots use the same one).

    Parameters:
    ------------------
    env: Current game.
    aid: Agent id.
    mode: Kind of action codes: 'dist', 'area' or 'both'.

    Return:
    -----------
    (real distance to the nearest rival capped at 8 or None, code of each of the 9
    actions, distance code of the nearest ally).
    '''
    team = env.agents[aid]['type']
    rivals, allies = [], []
    for other_id, other in env.agents.items():
        if not other['alive'] or other_id == aid:
            continue
        if other['type'] == team:
            allies.append(other['pos'])
        else:
            rivals.append(other['pos'])
    return rl_state(env.agents[aid]['pos'], rivals, allies, env.obstacles, env.distances,
                    police=team == 'police', mode=mode)


def epsilon_greedy(q_values: np.ndarray, mask: np.ndarray, eps: float) -> int:
    '''
    Choose an action among the legal ones.

    With probability eps a random legal action (explore); otherwise the legal action
    with the highest Q value (exploit). Ties are broken at random, so in a state never
    seen before (all Q = 0) the agent does not always stay still.

    Parameters:
    ------------------
    q_values: Q value of each of the 9 actions.
    mask: Boolean vector of length 9, True for the legal actions.
    eps: Exploration probability (0 = always greedy).

    Return:
    -----------
    Chosen action (0..8).
    '''
    legal = np.flatnonzero(mask)
    if random.random() < eps:
        return int(random.choice(legal))
    best = legal[q_values[legal] == q_values[legal].max()]
    return int(random.choice(best))


def epsilon_decay(eps_start: float, eps_end: float, episodes: int) -> float:
    '''
    Factor to multiply eps by after each episode so it goes from eps_start to eps_end.

    Parameters:
    ------------------
    eps_start: Exploration at the first episode.
    eps_end: Exploration at the last episode.
    episodes: Number of training episodes.

    Return:
    -----------
    Decay factor, between 0 and 1.
    '''
    return (eps_end / eps_start) ** (1 / episodes)


def random_policy(env: Environment, aid: str) -> int:
    '''
    Policy that plays a random legal action.

    Parameters:
    ------------------
    env: Current game.
    aid: Agent id.

    Return:
    -----------
    Random legal action (0..8).
    '''
    return int(random.choice(np.flatnonzero(env.get_action_mask(aid))))


def with_noise(policy: Policy, eps: float) -> Policy:
    '''
    Wrap a policy so that it plays a random legal action with probability eps.

    Used to evaluate like on the robots, where a little randomness breaks loops in which
    two deterministic policies repeat the same moves forever.

    Parameters:
    ------------------
    policy: Policy to wrap.
    eps: Probability of a random action.

    Return:
    -----------
    The noisy policy.
    '''
    def noisy(env: Environment, aid: str) -> int:
        if random.random() < eps:
            return random_policy(env, aid)
        return policy(env, aid)
    return noisy


def pick_opponent(opponents: Policy | list[Policy]) -> Policy:
    '''
    Opponent of one training game: the policy itself, or one drawn at random from a list.

    Parameters:
    ------------------
    opponents: One policy, or several (for example, every previous version of the rival).

    Return:
    -----------
    Policy to play the next game against.
    '''
    if isinstance(opponents, list):
        return random.choice(opponents)
    return opponents


class TabularAgent:
    '''
    Q-table shared by all the agents of one team.

    Subclasses (QLearningAgent) only define update(), the learning rule.
    '''

    def __init__(self, team: str, alpha: float = 0.1, gamma: float = 0.95,
                 state_mode: str = STATE_MODE, alpha_min: float | None = None,
                 factored: bool = False) -> None:
        '''
        Create an empty Q-table (unseen states start with Q = 0 for every action).

        Parameters:
        ------------------
        team: 'police' or 'thief'.
        alpha: Learning rate: how far Q moves towards the target in each update.
        gamma: Discount: weight of future rewards against the immediate one.
        state_mode: Kind of action codes of the state ('dist', 'area', 'both', 'risk' or 'rank').
        alpha_min: If given, the learning rate of each (state, action) is 1 / visits, never below
            alpha_min: the first visits learn fast and later ones average out the noise.
            None = always alpha.
        factored: True = one value per action_key (see comun/agent_state.py) instead of one row of
            9 values per state.
        '''
        self.team = team
        self.state_mode = state_mode
        self.alpha_min = alpha_min
        self.factored = factored
        self.alpha = alpha
        self.gamma = gamma
        if factored:
            self.Q = defaultdict(float)
            self.visits = defaultdict(int)
        else:
            self.Q = defaultdict(lambda: np.zeros(N_ACTIONS))
            self.visits = defaultdict(lambda: np.zeros(N_ACTIONS, dtype=np.int32))

    def q_values(self, s: State) -> np.ndarray:
        '''
        Q of the 9 actions in state s (0 for the unknown ones).

        Parameters:
        ------------------
        s: State of the agent.

        Return:
        -----------
        Array of 9 values.
        '''
        if self.factored:
            return factored_q(self.Q, s)
        return self.Q.get(s, np.zeros(N_ACTIONS))

    def learn(self, s: State, a: int, target: float) -> None:
        '''
        Move Q(s, a) towards `target` with the learning rate of this visit.

        Parameters:
        ------------------
        s: State where the action was taken.
        a: Action taken.
        target: Value Q(s, a) should move towards.
        '''
        key = action_key(s, a) if self.factored else s
        if self.alpha_min is None:
            rate = self.alpha
        elif self.factored:
            self.visits[key] += 1
            rate = max(self.alpha_min, 1.0 / self.visits[key])
        else:
            self.visits[key][a] += 1
            rate = max(self.alpha_min, 1.0 / self.visits[key][a])
        if self.factored:
            self.Q[key] += rate * (target - self.Q[key])
        else:
            self.Q[key][a] += rate * (target - self.Q[key][a])

    def act(self, env: Environment, aid: str, eps: float = 0.0) -> int:
        '''
        Action of one agent of this team (it is a Policy when eps = 0).

        Parameters:
        ------------------
        env: Current game.
        aid: Agent id.
        eps: Exploration probability (0 = greedy, used to evaluate).

        Return:
        -----------
        Chosen action (0..8).
        '''
        q_values = self.q_values(get_state(env, aid, self.state_mode))
        return epsilon_greedy(q_values, env.get_action_mask(aid), eps)

    def update(self, s: State, a: int, reward: float,
               s2: State | None, mask2: np.ndarray | None) -> None:
        '''
        Learning rule, defined by each subclass.

        Parameters:
        ------------------
        s: State before the step.
        a: Action taken.
        reward: Reward of the step.
        s2: State after the step, or None if the game ended for this agent.
        mask2: Legal actions in s2 (None if the game ended).
        '''
        raise NotImplementedError

    def train(self, env: Environment, opponents: Policy | list[Policy], episodes: int,
              eps_start: float = 1.0, eps_end: float = 0.05,
              verbose: bool = True) -> list[float]:
        '''
        Train against fixed opponent policies.

        Parameters:
        ------------------
        env: Game to train in.
        opponents: Policy of the other team, or a list of them: one is drawn at the start of every game.
        episodes: Number of training games.
        eps_start: Exploration at the first game.
        eps_end: Exploration at the last game.
        verbose: Print the progress in one line that is rewritten every episode.

        Return:
        -----------
        Mean reward per agent of every game (the learning curve).
        '''
        decay = epsilon_decay(eps_start, eps_end, episodes)
        eps = eps_start
        history = []
        for _ in range(episodes):
            env.reset()
            history.append(self.learn_game(env, pick_opponent(opponents), eps))
            eps = max(eps_end, eps * decay)
            if verbose:
                print(f'\r{len(history)}/{episodes} | eps {eps:.3f} | reward {history[-1]:7.2f}', end='', flush=True)
        if verbose:
            print()     # leave the last progress line and move to the next one
        return history

    def learn_game(self, env: Environment, opponent: Policy, eps: float) -> float:
        '''
        Play one game and learn from every step of our agents.

        Parameters:
        ------------------
        env: Game to play, already reset.
        opponent: Policy of the other team.
        eps: Exploration probability.

        Return:
        -----------
        Total reward of the game divided by our number of agents.
        '''
        mine = [aid for aid, a in env.agents.items() if a['type'] == self.team]

        # State and first action of each of our agents
        s = {aid: get_state(env, aid, self.state_mode) for aid in mine}
        a = {aid: epsilon_greedy(self.q_values(s[aid]), env.get_action_mask(aid), eps)
             for aid in mine}
        total_reward = 0.0

        while True:
            # Our actions plus the opponent's ones, then one step of the game
            actions = dict(a)
            for aid, agent in env.agents.items():
                if agent['alive'] and agent['type'] != self.team:
                    actions[aid] = opponent(env, aid)
            rewards, done = env.step(actions)

            # Learn from the step of every agent of ours that was still playing
            next_s, next_a = {}, {}
            for aid in a:
                total_reward += rewards[aid]
                if done or not env.agents[aid]['alive']:
                    self.update(s[aid], a[aid], rewards[aid], None, None)
                else:
                    next_s[aid] = get_state(env, aid, self.state_mode)
                    mask = env.get_action_mask(aid)
                    next_a[aid] = epsilon_greedy(self.q_values(next_s[aid]), mask, eps)
                    self.update(s[aid], a[aid], rewards[aid], next_s[aid], mask)

            if done:
                break
            s, a = next_s, next_a
        return total_reward / len(mine)


def save_tables(path: str | Path, *agents: TabularAgent) -> None:
    '''
    Save Q-tables as {'police': Q, 'thief': Q, 'state_mode': mode, 'factored': bool} with
    plain dicts.

    That is the format cerebro_node loads on the robots (a defaultdict with a lambda
    cannot be pickled).

    Parameters:
    ------------------
    path: .pkl file to write.
    *agents: agents to save, one per team.
    '''
    with open(path, 'wb') as f:
        tables = {agent.team: dict(agent.Q) for agent in agents}
        modes = {agent.team: agent.state_mode for agent in agents}
        same = len(set(modes.values())) == 1
        tables['state_mode'] = agents[0].state_mode if same else modes
        tables['factored'] = agents[0].factored
        pickle.dump(tables, f)


def load_agent(path: str | Path, team: str, agent_class: type[TabularAgent]) -> TabularAgent:
    '''
    Create an agent with a Q-table saved by save_tables.

    Parameters:
    ------------------
    path: .pkl file to read.
    team: 'police' or 'thief'.
    agent_class: QLearningAgent.

    Return:
    -----------
    Agent of `agent_class` with the saved table of `team`.
    '''
    with open(path, 'rb') as f:
        tables = pickle.load(f)
    mode = tables.get('state_mode', 'dist')
    if isinstance(mode, dict):      # a different kind of state for each team
        mode = mode[team]
    agent = agent_class(team, state_mode=mode, factored=tables.get('factored', False))
    agent.Q.update(tables[team])
    return agent


def frozen(agent: TabularAgent) -> TabularAgent:
    '''
    Copy of an agent that is not going to learn any more (for example a rival of a league).

    Parameters:
    ------------------
    agent: Agent to copy.

    Return:
    -----------
    New agent of the same class with a copy of the Q-table.
    '''
    clone = type(agent)(agent.team, agent.alpha, agent.gamma, agent.state_mode,
                        agent.alpha_min, agent.factored)
    clone.Q = copy.copy(agent.Q)
    return clone

def play(env: Environment, police: Policy, thief: Policy, games: int = 100) -> tuple[float, float]:
    '''
    Play games between two policies, without learning.

    Parameters:
    ------------------
    env: Game to play in.
    police: Policy of the police agents.
    thief: Policy of the thieves.
    games: Number of games.

    Return:
    -----------
    (mean fraction of thieves captured, mean number of steps per game).
    For the police a higher fraction is better; for the thieves, a lower one.
    '''
    captured, steps = [], []
    for _ in range(games):
        env.reset()
        done = False
        while not done:
            actions = {}
            for aid, agent in env.agents.items():
                if agent['alive']:
                    policy = police if agent['type'] == 'police' else thief
                    actions[aid] = policy(env, aid)
            _, done = env.step(actions)
        captured.append(sum(not a['alive'] for a in env.agents.values()) / env.n_thieves)
        steps.append(env.t)
    return float(np.mean(captured)), float(np.mean(steps))


def max_steps(obstacles: np.ndarray) -> int:
    '''
    Steps of a game: enough to cross the map a few times, 3 * (H + W).

    Parameters:
    ------------------
    obstacles: H x W obstacle matrix of the map.

    Return:
    -----------
    Step limit of the game.
    '''
    H, W = obstacles.shape
    return 3 * (H + W)


def new_game(pool: list, teams: list, shaping: float, rng: random.Random) -> Environment:
    '''
    Game on a random map of a pool (maps.load_pool) with random team sizes.

    Parameters:
    ------------------
    pool: (name, obstacles, distances) of every map.
    teams: (police, thieves) sizes to draw from.
    shaping: Shaping of the rewards (0 to evaluate).
    rng: Random generator.

    Return:
    -----------
    New game, already reset.
    '''
    _, obs, dist = rng.choice(pool)
    n_police, n_thieves = rng.choice(teams)
    return Environment(obs, n_police, n_thieves, max_steps(obs), 1, shaping, distances=dist)


def games_on(pool: list, police: Policy, thief: Policy, teams: list, games: int,
             rng: random.Random) -> tuple[float, float]:
    '''
    Play games on random maps of a pool, one map and team size drawn per game.

    Parameters:
    ------------------
    pool: (name, obstacles, distances) of every map.
    police: Policy of the police agents.
    thief: Policy of the thieves.
    teams: (police, thieves) sizes to draw from.
    games: Number of games.
    rng: Random generator.

    Return:
    -----------
    (mean fraction of thieves captured, mean fraction of the steps used).
    '''
    captured, steps = [], []
    for _ in range(games):
        env = new_game(pool, teams, 0.0, rng)
        c, s = play(env, police, thief, games=1)
        captured.append(c)
        steps.append(s / env.max_steps)
    return float(np.mean(captured)), float(np.mean(steps))


def moving_average(values: list[float], window: int = 50) -> np.ndarray:
    '''
    Smooth a learning curve.

    Parameters:
    ------------------
    values: Value of every episode.
    window: Number of episodes averaged in each point.

    Return:
    -----------
    Moving average (len(values) - window + 1 points).
    '''
    window = min(window, len(values))
    return np.convolve(values, np.ones(window) / window, mode='valid')


# ---------------------------------------------------------------- metrics (CSV)

def write_csv(path: str | Path, rows: list[dict], append: bool = False) -> None:
    '''
    Write rows to a CSV file (the header is the keys of the first row).

    Parameters:
    ------------------
    path: .csv file to write (its folder is created if needed).
    rows: One dict per row, all with the same keys.
    append: True = add the rows at the end of the file (the header is written only if the file
        is new); False = replace the file.
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not (append and path.exists())
    with open(path, 'a' if append else 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)
