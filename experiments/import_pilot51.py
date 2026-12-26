"""Verify matching pilot runs and register both with Inspector."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

from safetensors.torch import load_file
import torch

PILOT = Path("runs/pilot")
DEST = Path("checkpoints/nano-v51")
NAME = "joint-17.safetensors"


def verify(folder, reference):
    stats = json.loads((folder/"pilot.json").read_text())
    path = folder/NAME
    if sha256(path.read_bytes()).hexdigest() != stats["sha256"]:
        raise ValueError(f"{path}: checksum mismatch")
    state = load_file(path)
    if state.keys() != reference.keys() or not all(
        v.shape == reference[k].shape and torch.isfinite(v).all() for k,v in state.items()
    ):
        raise ValueError(f"{path}: incompatible weights")
    return stats


def main(source_dir="remote"):
    reference = load_file(DEST/"both"/NAME)
    mac, remote = [verify(PILOT/folder, reference) for folder in ("mac",source_dir)]
    for field in ("parameters","rows_sha256","seed","steps","transformers"):
        if mac[field] != remote[field]:
            raise ValueError(f"Different {field}")
    if mac["device"]!="cpu":
        raise ValueError("Expected CPU run on Mac")
    for source,label in (("mac","mac"),(source_dir,"kaggle-cpu" if remote["device"]=="cpu" else "kaggle-gpu")):
        folder = DEST/label
        folder.mkdir(exist_ok=True)
        for file in ("pilot.json", NAME):
            temp = folder/(file+".part")
            shutil.copyfile(PILOT/source/file,temp)
            temp.replace(folder/file)
    for result in (mac,remote):
        print(result['device'], result['fit_with_validation_s'],
              sum(result[k] for k in ("corpus_s","prepare_s","fit_with_validation_s")),
              result["validation"][-1]["dev"]["accuracy"],
              result["validation"][-1]["criteria"]["accuracy"])


if __name__=="__main__":
    main()
