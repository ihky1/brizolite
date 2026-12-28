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
        for name in ("/extra.zip","/code.zip"):
            with ZipFile(name) as archive:
                archive.extractall(work)
        with ZipFile("/data.zip") as archive:
            archive.extractall(work,["train.bin","cal.json"])
        subprocess.run([sys.executable,"-u","-m","experiments.v82"],cwd=work,check=True)
        result = BytesIO()
        with ZipFile(result,"w") as archive:
            for file in (Path(work)/"runs/v82").iterdir():
                archive.write(file,file.name)
        return result.getvalue()


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify free credits and zero spend limit first.")
    root = Path("runs/ray81")
    with ZipFile(root/"data.zip") as z:
        if set(z.namelist())!={"train.bin","teacher.jsonl","cal.json","manifest.json"} or z.testzip():
            raise ValueError("Invalid training archive")
    extra = Path("runs/ray82/extra.zip")
    with ZipFile(extra) as z:
        if set(z.namelist())!={"extra.bin","extra.json","actions.jsonl"} or z.testzip():
            raise ValueError("Invalid extra archive")
    bundle = extra.with_name("code.zip")
    package(bundle)
    launch(bundle,root,extra)


def package(bundle):
    with ZipFile(bundle,"w") as archive:
        for name in ("ray8_data","ray81_data","v8","v81","v82","ray82_data",
                     "prism07_model","prism07_data","prism08_data","prism08_demo","prism08_guard",
                     "prism09_data","prism09_demo","prism10_data","prism10_demo","vprism08","vprism09","vprism10"):
            archive.write(f"experiments/{name}.py")
        for file in [Path(".ettin/pytorch_model.bin"),*Path(".ettin").glob("*.json")]:
            archive.write(file)
        for path in Path("brizolite").glob("*.py"):
            archive.write(path)
        for name in ("0.7/ettin.safetensors","0.8/results.json","0.8/tuned.safetensors",
                     "0.9/results.json","0.9/expanded.safetensors","0.10/verify.safetensors"):
            archive.write("checkpoints/prism-v"+name)
        for seed in (17,29,43):
            archive.write(f"checkpoints/ray-v8.1/ray-{seed}.safetensors")


def launch(bundle,root,extra):
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(extra,"/extra.zip")
             .add_local_file(bundle,"/code.zip")
             .add_local_file(root/"data.zip","/data.zip"))
    app = modal.App("brizolite-ray82")
    job = app.function(image=image,gpu="H100",cpu=6,memory=24576,timeout=10800,
                       max_containers=1,retries=0,serialized=True)(remote)
    with modal.enable_output(),app.run():
        result = job.remote()
    with ZipFile(BytesIO(result)) as z:
        assert set(z.namelist())=={"training.json",*(f"{a}-{s}.safetensors" for a in ("control","prism") for s in (17,29,43))}
        assert z.testzip() is None
        z.extractall("runs/v82")


if __name__=="__main__":
    main()
