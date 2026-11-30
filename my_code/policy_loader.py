"""Load a policy by name from the policies/ folder next to this file.

    policies/<name>.py  -> module defining exactly one class with an act() method
    policies/<name>.pt  -> TorchScript file: obs (N,13,13,7) -> logits (N,21)

    get_policy("random_policy")
    get_policy("qmix_hard", deterministic=True)   # extra kwargs go to the constructor
"""
import importlib.util
import inspect
import os

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policies")


class TorchPolicy:
    """Wraps an exported .pt. Samples from softmax(logits) (as the kit's default, as far
    as I know); deterministic=True takes the argmax instead."""

    def __init__(self, path, deterministic=False):
        import torch

        self.net = torch.jit.load(path).eval()
        self.det = deterministic

    def act(self, obs):
        import torch

        with torch.no_grad():
            logits = self.net(torch.as_tensor(obs, dtype=torch.float32))
            if self.det:
                return logits.argmax(-1).numpy()
            return torch.distributions.Categorical(logits=logits).sample().numpy()


def get_policy(name, **kwargs):
    py, pt = (os.path.join(DIR, name + ext) for ext in (".py", ".pt"))
    if os.path.exists(py):
        spec = importlib.util.spec_from_file_location(f"policies_{name}", py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        classes = [c for _, c in inspect.getmembers(mod, inspect.isclass)
                   if c.__module__ == mod.__name__ and hasattr(c, "act")]
        if len(classes) != 1:
            raise ValueError(f"{py} must define exactly one class with an act() method "
                             f"(found {len(classes)})")
        return classes[0](**kwargs)
    if os.path.exists(pt):
        return TorchPolicy(pt, **kwargs)
    raise FileNotFoundError(f"no {name}.py or {name}.pt in {DIR}")
