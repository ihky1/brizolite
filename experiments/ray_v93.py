"""Same inference contract and trainable layers as Ray v9.2."""
from pathlib import Path
from safetensors.torch import load_file
from experiments.ray_v92 import Decomposer as Parent

CKPT = Path("checkpoints/ray-v9.3")


class Decomposer(Parent):
    def restore(self,seed=17):
        weights = load_file(CKPT/f"parser-{seed}.safetensors")
        if weights.keys()!=self.trainable().keys():
            raise ValueError("Unexpected Ray v9.3 weights")
        self.load_state_dict(weights,strict=False)
        return self.eval()
