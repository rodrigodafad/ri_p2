import numpy as np

from utils import State, TabularAgent


class QLearningAgent(TabularAgent):
    '''
    Q-learning agent: the tables, the policy and the training loop of TabularAgent plus the
    Q-learning update rule.
    '''

    def update(self, s: State, a: int, reward: float,
               s2: State | None, mask2: np.ndarray | None) -> None:
        '''
        Q-learning rule: Q(s, a) <- Q(s, a) + alpha * (target - Q(s, a))e

        Parameters:
        ------------------
        s: State before the step.
        a: Action taken.
        reward: Reward of the step.
        s2: State after the step, or None if the game ended for this agent.
        mask2: Legal actions in s2 (None if the game ended).
        '''
        if s2 is None:
            target = reward
        else:
            target = reward + self.gamma * self.q_values(s2)[mask2].max()
        self.learn(s, a, target)
