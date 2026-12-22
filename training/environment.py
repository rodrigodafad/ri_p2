import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Real distances on the grid come from the robots' package, so training and robots share them
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ros2_ws' / 'src' / 'escondite_ri'))
from escondite_ri.comun import actions
from escondite_ri.comun.agent_state import DistanceMaps
from escondite_ri.comun.rules import game_over, is_captured  

Cell = tuple[int, int]


class Environment:
    '''
    Police-and-thieves game on a grid, with the same rules as the robots (comun/rules.py)
    and the same moves (comun/actions.py).

    Attributes:
    ------------------
    MOVES: (row, column) change of each of the 9 actions.
    agents: dict {id: {'id', 'type' ('police' or 'thief'), 'pos' (row, column), 'alive'}}.
    t: steps played in the current game.
    '''

    MOVES = actions.MOVES

    def __init__(self, obstacles: np.ndarray, n_police: int = 2, n_thieves: int = 2,
                 max_steps: int = 200, capture_radius: int = 1, shaping: float = 0.0,
                 distances: DistanceMaps | None = None) -> None:
        '''
        Create the environment and place the agents at random.

        Parameters:
        ------------------
        obstacles: H x W matrix, 1 (or True) where there is an obstacle.
        n_police: Number of police agents.
        n_thieves: Number of thieves.
        max_steps: Steps after which the game ends (the thieves still free win).
        capture_radius: A thief is captured if a police agent is at most this many cells away in each axis.
        shaping: Extra reward per move of real distance to the nearest rival: the police earns it
            for getting closer and the thief for getting further. 0 = off.
        distances: Real distances of this map, if they are already computed (None = compute them
            when needed).
        '''
        self.obstacles = obstacles.astype(bool)
        self.H, self.W = obstacles.shape
        self.n_police = n_police
        self.n_thieves = n_thieves
        self.max_steps = max_steps
        self.capture_radius = capture_radius
        self.shaping = shaping
        # Real distances between cells (cached)
        self.distances = distances if distances is not None else DistanceMaps(self.obstacles)
        self.agents = {}
        self.t = 0
        self.reset()

    def reset(self) -> None:
        '''
        Start a new game: every agent alive on a different random free cell.
        '''
        self.t = 0
        free = np.argwhere(~self.obstacles)
        idx = np.random.choice(len(free), self.n_police + self.n_thieves, replace=False)
        self.agents = {}
        for k in range(self.n_police):
            aid = f"P{k}"
            self.agents[aid] = {'id': aid, 'type': 'police',
                                'pos': tuple(free[idx[k]]), 'alive': True}
        for k in range(self.n_thieves):
            aid = f"T{k}"
            self.agents[aid] = {'id': aid, 'type': 'thief',
                                'pos': tuple(free[idx[self.n_police + k]]), 'alive': True}

    # ---------- Legal actions ----------
    def get_action_mask(self, agent_id: str) -> np.ndarray:
        '''
        Legal actions of one agent: the ones that stay inside the map and off obstacles.

        Parameters:
        ------------------
        agent_id: Agent id.

        Return:
        -----------
        Boolean vector of length 9, True for every legal action.
        '''
        return actions.action_mask(self.agents[agent_id]['pos'], self.obstacles)

    # ---------- Real distances ----------
    def rival_distance(self, agent_id: str) -> int | None:
        '''
        Real distance (moves around obstacles) from an agent to its nearest living rival.

        Parameters:
        ------------------
        agent_id: Agent id.

        Return:
        -----------
        Number of moves, or None if no rival is alive.
        '''
        me = self.agents[agent_id]
        rivals = [a['pos'] for a in self.agents.values() if a['alive'] and a['type'] != me['type']]
        if not rivals:
            return None
        return min(self.distances.between(me['pos'], p) for p in rivals)

    # ---------- Collisions ----------
    def _resolve(self, proposed: dict[str, Cell], old_pos: dict[str, Cell]) -> dict[str, Cell]:
        '''
        Undo the moves that collide: two agents going to the same cell, or swapping cells.
        Those agents stay where they were.

        Parameters:
        ------------------
        proposed: Cell every agent wants to move to.
        old_pos: Cell of every agent before the step.

        Return:
        -----------
        Final cell of every agent.
        '''
        final = dict(proposed)
        by_target = defaultdict(list)
        for aid, tgt in proposed.items():
            by_target[tgt].append(aid)
        for tgt, aids in by_target.items():
            if len(aids) > 1:
                for aid in aids:
                    final[aid] = old_pos[aid]
        ids = list(proposed.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                if proposed[a] == old_pos[b] and proposed[b] == old_pos[a]:
                    final[a] = old_pos[a]
                    final[b] = old_pos[b]
        return final

    # ---------- Capture ----------
    def _is_captured(self, thief_id: str) -> bool:
        '''
        Whether a living police agent is within `capture_radius` of the thief.

        Parameters:
        ------------------
        thief_id: Id of the thief.

        Return:
        -----------
        True if the thief is captured.
        '''
        police = [a['pos'] for a in self.agents.values() if a['type'] == 'police' and a['alive']]
        return is_captured(self.agents[thief_id]['pos'], police, self.capture_radius)

    # ---------- Step ----------
    def step(self, actions_dict: dict[str, int]) -> tuple[dict[str, float], bool]:
        '''
        Move every agent at the same time, resolve collisions and captures, and give rewards.

        Parameters:
        ------------------
        actions_dict: Action (0..8) of every living agent. An illegal action leaves the agent still.

        Return:
        -----------
        Reward of every agent and whether the game has ended.
        '''
        self.t += 1
        old_pos = {aid: a['pos'] for aid, a in self.agents.items() if a['alive']}
        old_dist = {aid: self.rival_distance(aid) for aid in old_pos} if self.shaping else {}
        proposed = {}
        for aid, action in actions_dict.items():
            if not self.agents[aid]['alive']:
                continue
            proposed[aid] = actions.apply_action(self.agents[aid]['pos'], action, self.obstacles)

        final = self._resolve(proposed, old_pos)
        for aid, pos in final.items():
            self.agents[aid]['pos'] = pos

        newly_captured = []
        for aid, a in self.agents.items():
            if a['type'] == 'thief' and a['alive'] and self._is_captured(aid):
                a['alive'] = False
                newly_captured.append(aid)

        rewards = self._compute_rewards(newly_captured)
        # After a capture the nearest rival changes, so that step has no shaping
        for aid, before in old_dist.items() if not newly_captured else []:
            if self.agents[aid]['alive'] and before is not None:
                after = self.rival_distance(aid)
                if after is not None:
                    gain = before - after if self.agents[aid]['type'] == 'police' else after - before
                    rewards[aid] += self.shaping * gain
        return rewards, self._is_done()

    # ---------- Rewards ----------
    def _compute_rewards(self, newly_captured: list[str]) -> dict[str, float]:
        '''
        Rewards of one step.

        Police: -0.05 per step, +100 / n_police per capture, -100 if time runs out.
        Thief: +0.01 per step free, -100 when captured, +100 if still free at the end.

        Parameters:
        ------------------
        newly_captured: Ids of the thieves captured in this step.

        Return:
        -----------
        Reward of every agent.
        '''
        rewards = {aid: 0.0 for aid in self.agents}
        for aid, a in self.agents.items():
            if a['type'] == 'police' and a['alive']:
                rewards[aid] -= 0.05
            elif a['type'] == 'thief' and a['alive']:
                rewards[aid] += 0.01

        for tid in newly_captured:
            rewards[tid] -= 100.0
            for aid, a in self.agents.items():
                if a['type'] == 'police':
                    rewards[aid] += 100.0 / self.n_police

        if self.t >= self.max_steps:
            for aid, a in self.agents.items():
                if a['type'] == 'thief' and a['alive']:
                    rewards[aid] += 100.0
                elif a['type'] == 'police':
                    rewards[aid] -= 100.0
        return rewards

    def _is_done(self) -> bool:
        '''
        Whether the game has ended.

        Return:
        -----------
        True after `max_steps` steps or when no thief is left free.
        '''
        free_thieves = sum(a['alive'] and a['type'] == 'thief' for a in self.agents.values())
        return game_over(self.t, free_thieves, self.max_steps)
