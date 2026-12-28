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
        subprocess.run([sys.executable,"-u","-m","experiments.v83"],cwd=work,check=True)
        result = BytesIO()
        with ZipFile(result,"w") as archive:
            for file in (Path(work)/"runs/v83").iterdir():
                archive.write(file,file.name)
        return result.getvalue()


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify free credits and zero spend limit first.")
    root = Path("runs/ray83")
    with ZipFile(root/"data.zip") as z:
        if set(z.namelist())!={"train.bin","cal.json","manifest.json"} or z.testzip():
            raise ValueError("Invalid training archive")
    bundle = root/"code.zip"
    with ZipFile(bundle,"w") as archive:
        for name in ("ray8_data","ray81_data","v8","v81","ray83_data","v83"):
            archive.write(f"experiments/{name}.py")
        for file in [Path(".ettin/pytorch_model.bin"),*Path(".ettin").glob("*.json")]:
            archive.write(file)
        for seed in (17,29,43):
            archive.write(f"checkpoints/ray-v8.2/prism-{seed}.safetensors")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/code.zip")
             .add_local_file(root/"data.zip","/data.zip"))
    app = modal.App("brizolite-ray83")
    job = app.function(image=image,gpu="H100",cpu=6,memory=24576,timeout=1200,
                       max_containers=1,retries=0,serialized=True)(remote)
    with modal.enable_output(),app.run():
        result = job.remote()
    with ZipFile(BytesIO(result)) as z:
        assert set(z.namelist())=={"training.json","ray-17.safetensors","ray-29.safetensors","ray-43.safetensors"}
        assert z.testzip() is None
        z.extractall("runs/v83")


if __name__=="__main__":
    main()
