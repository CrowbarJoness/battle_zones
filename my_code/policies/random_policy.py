import numpy as np


class RandomPolicy:
    def act(self, obs):
        return np.random.randint(21, size=len(obs))
