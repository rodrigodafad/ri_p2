import random

from environment import Environment
from escondite_ri.brain_logic import Brain, GreedyBrain, Observation, VoronoiBrain

CLASSES = {'greedy': GreedyBrain, 'voronoi': VoronoiBrain}


def as_policy(brain_class: type[Brain], role: str):
    '''
    Wrap a brain of the robots (brain_logic.py) as a training policy, so that the heuristics
    that are trained against and evaluated are the same code that runs in Gazebo.

    Parameters:
    ------------------
    brain_class: GreedyBrain or VoronoiBrain.
    role: 'seeker' (police) or 'hider' (thief).

    Return:
    -----------
    Function (env, agent id) -> action 0..8.
    '''
    brain = brain_class(role)
    brain.rng = random          # same random generator as the training, so seeds are respected

    def policy(env: Environment, aid: str) -> int:
        '''
        Choose the action of one agent of the game.

        Parameters:
        ------------------
        env: game being played.
        aid: id of the agent.

        Return:
        -----------
        Action 0..8.
        '''
        me = env.agents[aid]
        allies = [a['pos'] for i, a in env.agents.items() if a['alive'] and i != aid and a['type'] == me['type']]
        rivals = [a['pos'] for a in env.agents.values() if a['alive'] and a['type'] != me['type']]
        brain._distances = env.distances
        return brain.decide(Observation(me['pos'], env.obstacles, None, allies, rivals))

    return policy


POLICE = {name: as_policy(brain, 'seeker') for name, brain in CLASSES.items()}
THIEVES = {name: as_policy(brain, 'hider') for name, brain in CLASSES.items()}
