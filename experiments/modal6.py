"""Single ephemeral GPU job. Confirm zero net spend and free credits before launch."""
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import modal
from experiments.modal51 import ROOT, FILES


def remote(version):
    with tempfile.TemporaryDirectory() as work:
        with ZipFile("/pilot.zip") as archive:
            archive.extractall(work)
        module = "experiments.jepa.train02" if version.startswith("jepa02") else f"experiments.v{version}"
        args = ["--expanded-only"] if version == "jepa02x" else []
        subprocess.run([sys.executable, "-u", "-m", module, *args], cwd=work, check=True)
        output = Path(work)/f"runs/v{version}"
        result = BytesIO()
        with ZipFile(result,"w") as archive:
            for file in output.rglob("*"):
                if file.is_file():
                    archive.write(file,file.relative_to(output))
        return result.getvalue()


def main():
    version = sys.argv[1] if len(sys.argv)>1 else "6"
    if sys.argv[1:] not in ([],["61"],["62"],["63"],["64"],["65"],["65r"],["66"],["7"],["jepa02"],["jepa02x"],["prism"],["prism03"],["prism04"],["prism05"],["prism06"],["prism07"],["prism08"],["prism09"],["prism10"]):
        raise SystemExit("Expected no arguments, 61, 62, 63, 64, 65, 65r, 66, 7, jepa02, jepa02x, prism, prism03, prism04, prism05, prism06, prism07, prism08, prism09 or prism10")
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify available free credits and Workspace spend limit $0 first.")
    bundle = ROOT/f"runs/input{version}.zip"
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=1) as archive:
        patterns = FILES
        if version.startswith("jepa02"):
            patterns = ["LICENSE","brizolite/*.py","experiments/__init__.py","experiments/jepa/*.py",
                        ".ettin/*.json",".ettin/pytorch_model.bin"]
        if version=="prism":
            patterns = ["LICENSE","brizolite/*.py","experiments/__init__.py","experiments/vprism.py",
                        "experiments/prism_data.py","experiments/jepa/*.py",".ettin/*.json",
                        ".ettin/pytorch_model.bin","checkpoints/nano-v6.6/full/joint-*.safetensors"]
        if version in ("prism03","prism04","prism05","prism06"):
            patterns = ["LICENSE","brizolite/*.py","experiments/__init__.py","experiments/vprism*.py",
                        "experiments/prism*data.py","experiments/jepa/*.py",".ettin/*.json",
                        ".ettin/pytorch_model.bin","checkpoints/ray-prism/ray-17.safetensors"]
        if version=="prism07":
            patterns = ["LICENSE","brizolite/*.py","experiments/__init__.py","experiments/vprism*.py",
                        "experiments/prism*data.py","experiments/prism07_model.py","experiments/jepa/*.py",
                        ".ettin/*.json",".ettin/pytorch_model.bin"]
        if version in ("prism08","prism09","prism10"):
            patterns = ["LICENSE","brizolite/*.py","experiments/__init__.py","experiments/vprism08.py",
                        "experiments/prism08_data.py","experiments/prism07_data.py","experiments/prism07_model.py",
                        ".ettin/*.json",".ettin/pytorch_model.bin","runs/prism08/ground.json",
                        "checkpoints/prism-v0.7/ettin.safetensors"]
        if version in ("prism09","prism10"):
            patterns += ["experiments/vprism09.py","experiments/prism09_data.py","experiments/prism08_demo.py",
                         "experiments/prism08_guard.py","runs/prism08/train.json",
                         "checkpoints/prism-v0.8/tuned.safetensors","checkpoints/prism-v0.8/results.json"]
        if version=="prism10":
            patterns.remove("runs/prism08/ground.json")
            patterns += ["experiments/vprism10.py","experiments/prism10_data.py","experiments/prism09_demo.py",
                         "checkpoints/prism-v0.9/expanded.safetensors","checkpoints/prism-v0.9/results.json"]
        if version=="7":
            patterns = ["LICENSE","brizolite/*.py","experiments/__init__.py","experiments/v7.py",
                        ".ettin/*.json",".ettin/pytorch_model.bin","checkpoints/nano-v6.6/full/joint-*.safetensors"]
        if version=="63":
            patterns = [f for f in FILES if not f.startswith("checkpoints/")] + [
                "runs/ettin68/*.json","runs/ettin68/pytorch_model.bin",
                "checkpoints/nano-v6.2/training.json","checkpoints/nano-v6.2/mixed/joint-*.safetensors"]
        for pattern in patterns:
            if version not in ("63","7","prism","prism03","prism04","prism05","prism06","prism08","prism09","prism10") and pattern.startswith("checkpoints/"):
                pattern = ("checkpoints/nano-v6.5/semantic/joint-*.safetensors" if version=="66"
                           else "checkpoints/nano-v6.4/binding/joint-*.safetensors" if version in ("65","65r")
                           else "checkpoints/nano-v6.3/nano/joint-*.safetensors" if version=="64"
                           else "checkpoints/nano-v61/logic/*.safetensors" if version=="62"
                           else "checkpoints/nano-v6/composition/*.safetensors" if version=="61"
                           else "checkpoints/nano-v51/both/*.safetensors")
            for file in ROOT.glob(pattern):
                archive.write(file,file.relative_to(ROOT))
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/pilot.zip"))
    app = modal.App(f"brizolite-nano{version}")
    job = app.function(image=image,gpu=["A10","L4","T4"],cpu=2,memory=8192,timeout=900,
                       max_containers=1,retries=0,serialized=True)(remote)
    with modal.enable_output(), app.run():
        result = job.remote(version)
    with ZipFile(BytesIO(result)) as z:
        assert len(z.namelist()) == {"prism10":2,"prism09":3,"prism08":5,"prism07":6,"prism06":5,"prism05":5,"prism04":5,"prism03":3,"prism":3,"jepa02x":4,"jepa02":13,"7":4,"66":11,"65r":5,"65":8,"64":8,"63":10,"62":19}.get(version,13) and z.testzip() is None
        z.extractall(ROOT/f"runs/v{version}")


if __name__=="__main__":
    main()
