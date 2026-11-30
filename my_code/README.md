# my_code: Battle-Zones battle viewer

Our own code, kept separate from the course package (`battle_zones/`). Do not edit the course files.

## Requirements

- Linux, macOS, or Windows with **WSL2** (the engine is compiled with g++ and is a Linux build)
- Python 3.9 to 3.11 (what `magent2==0.3.4` supports, as far as we know)
- `g++` and `git` (Ubuntu: `sudo apt install g++ python3-venv git`)
- A display for the viewer window (on Windows: WSLg, included in Windows 11)

## Setup

Run from the repo root (the folder containing `setup.py`):

```bash
git clone <repo-url> && cd <repo-folder>
python3 -m venv .venv && source .venv/bin/activate
pip install magent2==0.3.4 torch pygame matplotlib pillow
pip install -e .          # compiles the C++ engine, ~10 s
```

Check:

```bash
python -c "import battle_zones as bz; env=bz.parallel_env('hard'); obs,_=env.reset(seed=0); print(len(obs))"   # 162
```

## Run the viewer

```bash
python my_code/battle_viewer.py
```

It plays one episode, then opens a window. Controls:

| Key / mouse | Action |
|---|---|
| Space | play / pause |
| Left / Right | step back / forward |
| PgUp / PgDn | -10 / +10 steps |
| Home / End | first / last step |
| Up / Down | double / halve the speed |
| click or drag the bar under the map | seek |
| hover an agent (while paused) | id, HP, last and next action |
| F | toggle fullscreen |
| Esc or Q | quit |

## Choose the policies

Policies live in `my_code/policies/`, one per file. Red and blue are chosen independently by **file name** (without the extension). Edit the last line of `my_code/battle_viewer.py`:

```python
play("random_policy", "random_policy", setting="hard", seed=0)
play("qmix_hard", "random_policy")          # trained policy vs random
```

Two kinds of file:

- **`<name>.py`**: a module with exactly one class that has an `act(obs)` method. `obs` is a batch `(N, 13, 13, 7)` and `act` returns N integers in 0..20.
  ```python
  # my_code/policies/random_policy.py
  import numpy as np

  class RandomPolicy:
      def act(self, obs):
          return np.random.randint(21, size=len(obs))
  ```
- **`<name>.pt`**: a TorchScript export (`obs (N,13,13,7)` to logits `(N,21)`). Just drop the file in `policies/`. Actions are sampled from the softmax of the logits. For argmax, use `get_policy("<name>", deterministic=True)` and pass the result to `play(...)`.

Optional hooks for policies with memory: a `reset()` method is called before the episode, and if `act` has an `ids` parameter it receives the agent names of the batch rows.

Observations are in each agent's own frame (blue is mirrored by the environment), so the same policy works for both teams.
