"""One bounded job, stream checkpoints individually to avoid a giant return payload."""
import os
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
        subprocess.run([sys.executable,"-u","-m","experiments.ray_v102"],cwd=work,check=True)
        for file in sorted((Path(work)/"runs/ray102-model").iterdir()):
            yield file.name,file.read_bytes()


def main():
    if os.getenv("MODAL_ZERO_SPEND_CONFIRMED")!="yes":
        raise SystemExit("Verify remaining free credits and zero spend cap first.")
    root = Path("runs/ray102")
    dest = Path("runs/ray102-model")
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(root/"data.zip") as z:
        if set(z.namelist())!={"natural.json","sources.json"} or z.testzip():
            raise ValueError("Invalid training archive")
    bundle = root/"code.zip"
    with ZipFile(bundle,"w") as archive:
        for name in ("ray8_data","ray81_data","v8","v81","ray9_data","ray84_data","ray_v9","ray91_data",
                     "ray92_data","ray93_data","ray94_data","ray_v92","ray_v94","ray_v95","ray_v96",
                     "ray96_teacher","ray97_teacher","ray_v97","ray_v98","ray_v10","ray_v101","ray_v102","ray102_data","ray102_teacher","ray101_data","ray101_teacher","ray10_teacher","prism07_data","prism07_model"):
            archive.write(f"experiments/{name}.py")
        archive.write("checkpoints/ray-v10/core-17.safetensors")
        archive.write("checkpoints/ray-v10.1/judgment-17.safetensors")
        e5 = Path.home()/".cache/huggingface/hub/models--intfloat--multilingual-e5-small/snapshots/614241f622f53c4eeff9890bdc4f31cfecc418b3"
        for name in ("config.json","model.safetensors","tokenizer.json","tokenizer_config.json","special_tokens_map.json","sentencepiece.bpe.model"):
            archive.write(e5/name,"e5/"+name)
        for path in (Path("runs/ettin68"),):
            for file in [path/"pytorch_model.bin",*path.glob("*.json")]:
                archive.write(file)
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("torch==2.8.0","transformers==4.57.3","safetensors==0.6.2","numpy==2.2.6")
             .add_local_file(bundle,"/code.zip")
             .add_local_file(root/"data.zip","/data.zip"))
    app = modal.App("brizolite-ray102")
    job = app.function(image=image,gpu="H100",cpu=6,memory=32768,timeout=1800,
                       max_containers=1,serialized=True)(remote)
    expected = {"training.json","question-hashes.json","e5-17.safetensors","dual-17.safetensors"}
    with modal.enable_output(),app.run():
        for name,content in job.remote_gen():
            expected.remove(name)
            dest.mkdir(exist_ok=True)
            (dest/name).write_bytes(content)
    assert not expected


if __name__=="__main__":
    main()
