"""One bounded Ray study. Upload only the explicit training inputs."""
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import modal
import subprocess
import sys
import tempfile


def remote(version):
    with tempfile.TemporaryDirectory() as work:
        with ZipFile("/pilot.zip") as archive:
            archive.extractall(work)
        subprocess.run([sys.executable,"-u","-m","experiments.v8"],cwd=work,check=True)
        result = BytesIO()
        with ZipFile(result,"w") as archive:
            for file in (Path(work)/"runs/v8").iterdir():
                archive.write(file,file.name)
        return result.getvalue()


TEACHER = (Path.home()/".cache/huggingface/hub/models--cross-encoder--nli-MiniLM2-L6-H768/snapshots"
           /"b95119ce93d3e065de6214e38cd4a97b0f2f2c6d")


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify free credits and zero spend limit first.")
    bundle = Path("runs/ray8/input.zip")
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=1) as archive:
        for path in ("experiments/v8.py","experiments/ray8_data.py",
                     "runs/ray8/train.npy","runs/ray8/teacher.jsonl","runs/ray8/manifest.json"):
            archive.write(path)
        for folder,dest,weight in [(Path(".ettin"),".ettin","pytorch_model.bin"),
                                   (TEACHER,"teacher","model.safetensors")]:
            for path in [folder/weight,*folder.glob("*.json"),*folder.glob("merges.txt")]:
                archive.write(path,f"{dest}/{path.name}")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/pilot.zip"))
    app = modal.App("brizolite-ray8")
    job = app.function(image=image,gpu="A10",cpu=3,memory=12288,timeout=3600,
                       max_containers=1,retries=0,serialized=True)(remote)
    with modal.enable_output(),app.run():
        result = job.remote("8")
    with ZipFile(BytesIO(result)) as z:
        assert set(z.namelist())=={"training.json","ray-17.safetensors","ray-29.safetensors","ray-43.safetensors"}
        assert z.testzip() is None
        z.extractall("runs/v8")


if __name__=="__main__":
    main()
