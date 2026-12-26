"""One GPU pilot. Verify a $0 net spend limit in Modal before running."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import modal

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/"runs/pilot/modal51.zip"
FILES = ["LICENSE","brizolite/*.py","experiments/*.py","data/nano/dev.jsonl",
         "data/nano/test.jsonl","data/nano-v4/SOURCES.md","runs/v4/train.jsonl",
         "runs/v4/real.jsonl","checkpoints/nano-v41/joint-17.safetensors",
         ".ettin/*.json",".ettin/pytorch_model.bin"]


def pack():
    BUNDLE.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(BUNDLE,"w",ZIP_DEFLATED,compresslevel=1) as archive:
        for pattern in FILES:
            entries = sorted(ROOT.glob(pattern))
            if not entries:
                raise FileNotFoundError(pattern)
            for path in entries:
                archive.write(path,path.relative_to(ROOT))


def remote():
    with tempfile.TemporaryDirectory() as work:
        with ZipFile("/pilot.zip") as archive:
            archive.extractall(work)
        subprocess.run([sys.executable,"-u","-m","experiments.pilot51","--device","cuda",
                        "--out","result"],cwd=work,check=True)
        return tuple((Path(work)/"result"/name).read_bytes()
                     for name in ("pilot.json","joint-17.safetensors"))


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify available free credits and Workspace spend limit $0 first.")
    pack()
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(BUNDLE,"/pilot.zip"))
    app = modal.App("brizolite-nano51-gpu")
    job = app.function(image=image,gpu=["L4","A10","T4"],cpu=2,memory=8192,timeout=600,
                       max_containers=1,retries=0,serialized=True)(remote)
    start = perf_counter()
    with modal.enable_output(), app.run():
        stats, weights = job.remote()
    folder = ROOT/"runs/pilot/modal"
    folder.mkdir(exist_ok=True)
    (folder/"joint-17.safetensors").write_bytes(weights)
    (folder/"pilot.json").write_bytes(stats)
    (folder/"elapsed.txt").write_text(str(perf_counter()-start))


if __name__=="__main__":
    main()
