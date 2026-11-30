import numpy as np

ATTACK_OFFSETS = [
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
]  # (dx, dy) -> actions 13..20[cite: 2]
STAY_ACTION = 6  # (dx, dy) = (0, 0)[cite: 2]
CENTER = 6  # VIEW_RADIUS = 6 -> (13, 13) obs[cite: 2]


class LowestHPAttackPolicy:
    def act(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs)
        single = arr.ndim == 3
        if single:
            arr = arr[None, ...]

        actions = np.full(len(arr), STAY_ACTION, dtype=np.int64)
        presence = arr[..., 3]  # other_presence[cite: 2]
        hp = arr[..., 4]        # other_hp[cite: 2]

        for i in range(len(arr)):
            best_hp = np.inf
            best_action = STAY_ACTION
            for idx, (dx, dy) in enumerate(ATTACK_OFFSETS):
                r, c = CENTER + dy, CENTER + dx
                if presence[i, r, c] > 0:
                    enemy_hp = hp[i, r, c]
                    if enemy_hp < best_hp:
                        best_hp = enemy_hp
                        best_action = 13 + idx
            actions[i] = best_action

        return actions[0] if single else actions