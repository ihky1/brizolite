"""One bounded job, persist outputs independently of the client."""
import os
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import modal


VOLUME = "brizolite-ray11-knowledge-17"
volume = modal.Volume.from_name(VOLUME,create_if_missing=True)


def remote():
    with tempfile.TemporaryDirectory() as work:
        for name in ("/data.zip","/code.zip","/natural.zip"):
            with ZipFile(name) as archive:
                archive.extractall(work)
        (Path(work)/"e5/model.safetensors").symlink_to("/base.safetensors")
        out = Path("/weights/seed17")
        subprocess.run([sys.executable,"-u","-m","experiments.ray_v11"],cwd=work,check=True,
                       env={**os.environ,"RAY11_OUTPUT":str(out)})
        hashes = {p.name:sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
        (out/"checksums.json").write_text(json.dumps(hashes,indent=2))
        volume.commit()
        return hashes


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify remaining free credits and zero spend cap first.")
    root = Path("runs/ray11")
    dest = Path("runs/ray11-verified")
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile("runs/ray103/data.zip") as z:
        if set(z.namelist())!={"rows.json","examples.bin","manifest.json"} or z.testzip():
            raise ValueError("Invalid training archive")
    bundle = root/"code.zip"
    with ZipFile(bundle,"w") as archive:
        for name in ("ray8_data","ray81_data","v8","v81","ray9_data","ray84_data","ray_v9","ray91_data",
                     "ray92_data","ray93_data","ray94_data","ray_v92","ray_v94","ray_v95","ray_v96",
                     "ray96_teacher","ray97_teacher","ray_v97","ray_v98","ray_v10","ray_v101","ray_v102","ray_v103","ray_v11","ray11_contrast","ray102_data","ray102_teacher","ray101_data","ray101_teacher","ray10_teacher","prism07_data","prism07_model"):
            archive.write(f"experiments/{name}.py")
        archive.write("checkpoints/ray-v10.3/unified-17.safetensors")
        archive.write("checkpoints/ray-v10.4/control.safetensors")
        for file in ("e5-17.safetensors","training.json"):
            archive.write("checkpoints/ray-v10.2/"+file)
        e5 = Path.home()/".cache/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots/614241f622f53c4eeff9890bdc4f31cfecc418b3"
        for name in ("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","sentencepiece.bpe.model"):
            archive.write(e5/name,"e5/"+name)
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/code.zip")
             .add_local_file(root/"natural.zip","/natural.zip")
             .add_local_file((e5/"model.safetensors").resolve(),"/base.safetensors")
             .add_local_file("runs/ray103/data.zip","/data.zip"))
    app = modal.App("brizolite-ray11")
    job = app.function(image=image,gpu="H100",cpu=6,memory=32768,timeout=610,retries=0,volumes={"/weights":volume},
                       max_containers=1,serialized=True)(remote)
    expected = {"training.json","partial-layers.safetensors","full-layers.safetensors",
                *(f"full-{i}.safetensors" for i in range(0,250037,40000))}
    with modal.enable_output(),app.run():
        hashes = job.remote()
    assert hashes.keys()==expected
    subprocess.run(["modal","volume","get",VOLUME,"seed17",str(dest)],check=True)
    for name,digest in hashes.items():
        assert sha256((dest/name).read_bytes()).hexdigest()==digest


if __name__=="__main__":
    main()
