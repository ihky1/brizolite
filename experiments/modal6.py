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


def remote():
    with tempfile.TemporaryDirectory() as work:
        with ZipFile("/pilot.zip") as archive:
            archive.extractall(work)
        subprocess.run([sys.executable,"-u","-m","experiments.v6"],cwd=work,check=True)
        output = Path(work)/"runs/v6"
        result = BytesIO()
        with ZipFile(result,"w") as archive:
            for file in output.rglob("*"):
                if file.is_file():
                    archive.write(file,file.relative_to(output))
        return result.getvalue()


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify available free credits and Workspace spend limit $0 first.")
    bundle = ROOT/"runs/input6.zip"
    with ZipFile(bundle,"w",ZIP_DEFLATED,compresslevel=1) as archive:
        for pattern in FILES:
            if pattern.startswith("checkpoints/"):
                pattern = "checkpoints/nano-v51/both/*.safetensors"
            for file in ROOT.glob(pattern):
                archive.write(file,file.relative_to(ROOT))
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/pilot.zip"))
    app = modal.App("brizolite-nano6")
    job = app.function(image=image,gpu=["A10","L4","T4"],cpu=2,memory=8192,timeout=900,
                       max_containers=1,retries=0,serialized=True)(remote)
    with modal.enable_output(), app.run():
        result = job.remote()
    with ZipFile(BytesIO(result)) as z:
        assert len(z.namelist()) == 13 and z.testzip() is None
        z.extractall(ROOT/"runs/v6")


if __name__=="__main__":
    main()
