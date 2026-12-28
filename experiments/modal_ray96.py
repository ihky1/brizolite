"""Single bounded GPU run. Stage only clean training inputs and base weights."""
import os
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import modal


def remote():
    with tempfile.TemporaryDirectory() as work:
        for name in ("/data.zip","/code.zip"):
            with ZipFile(name) as archive:
                archive.extractall(work)
        subprocess.run([sys.executable,"-u","-m","experiments.ray_v96"],cwd=work,check=True)
        result = BytesIO()
        with ZipFile(result,"w") as archive:
            for file in (Path(work)/"runs/ray96-model").iterdir():
                archive.write(file,file.name)
        return result.getvalue()


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify free credits and zero spend limit first.")
    root = Path("runs/ray96")
    with ZipFile(root/"data.zip") as z:
        if set(z.namelist())!={"rows.json"} or z.testzip():
            raise ValueError("Invalid training archive")
    bundle = root/"code.zip"
    with ZipFile(bundle,"w") as archive:
        for name in ("ray8_data","ray81_data","v8","v81","ray9_data","ray84_data","ray_v9","ray91_data","ray_v92","ray92_data","ray93_data","ray94_data","ray_v94","ray_v95","ray_v96"):
            archive.write(f"experiments/{name}.py")
        for file in [Path(".ettin/pytorch_model.bin"),*Path(".ettin").glob("*.json")]:
            archive.write(file)
        for seed in (17,29,43):
            archive.write(f"checkpoints/ray-v9/executor-{seed}.safetensors")
            archive.write(f"checkpoints/ray-v9.4/parser-{seed}.safetensors")
            archive.write(f"checkpoints/ray-v9.5/hybrid-{seed}.safetensors")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/code.zip")
             .add_local_file(root/"data.zip","/data.zip"))
    app = modal.App("brizolite-ray96")
    job = app.function(image=image,gpu="H100",cpu=6,memory=24576,timeout=1200,
                       max_containers=1,retries=0,serialized=True)(remote)
    with modal.enable_output(),app.run():
        result = job.remote()
    with ZipFile(BytesIO(result)) as z:
        assert set(z.namelist())=={"training.json",*(f"{a}-{s}.safetensors" for a in ("abstract","no_kd") for s in (17,29,43))}
        assert z.testzip() is None
        z.extractall("runs/ray96-model")


if __name__=="__main__":
    main()
