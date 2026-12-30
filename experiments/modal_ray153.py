"""One fixed-budget job. Remote evaluation labels are deliberately absent."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile
import modal

NAME = 'brizolite-nova153-17b'
volume = modal.Volume.from_name(NAME,create_if_missing=True)


def remote():
    with tempfile.TemporaryDirectory() as work:
        for name in ('/tokens.zip','/source.zip'):
            with ZipFile(name) as f:
                f.extractall(work)
        (Path(work)/'base/model.safetensors').symlink_to('/qwen.safetensors')
        out = Path('/output/seed17')
        subprocess.run([sys.executable,'-u','-m','experiments.ray_v153'],cwd=work,
                       env={**os.environ,'NOVA_OUTPUT':str(out)},check=True)
        checks = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()}
        (out/'checksums.json').write_text(json.dumps(checks,indent=2))
        volume.commit()
        return checks


def main():
    if os.getenv('MODAL_ZERO_SPEND_CONFIRMED')!='yes':
        raise SystemExit('Free credit budget and zero cap required')
    root = Path('runs/ray153')
    base = Path('runs/ray12/base')
    dest = root/'verified'
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(root/'source.zip','w') as z:

        for f in ('ray12_data','ray_v12','ray121_data','ray_v121','ray_v144','ray142_teacher','ray_v15','ray15_format','ray152_format','ray_v152','ray153_features','ray_v153'):
            z.write(f'experiments/{f}.py')
        for name in ('foundation','direct','compat'):
            z.write(f'checkpoints/ray-v15/{name}.safetensors',name+'.safetensors')
        for name in ('distilled','router'):
            z.write(f'checkpoints/ray-v15.2/{name}.safetensors',name+'.safetensors')
        for f in ('config','tokenizer','tokenizer_config','generation_config'):
            z.write(base/f'{f}.json',f'base/{f}.json')
    image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('torch==2.8.0','transformers==4.57.3','safetensors==0.6.2','numpy==2.2.6')
             .add_local_file(root/'source.zip','/source.zip')
             .add_local_file(root/'tokens.zip','/tokens.zip')
             .add_local_file(base/'model.safetensors','/qwen.safetensors'))
    app = modal.App('brizolite-nova153')
    job = app.function(image=image,gpu='H100',cpu=6,memory=32768,timeout=900,retries=0,
                       volumes={'/output':volume},max_containers=1,serialized=True)(remote)
    with modal.enable_output(),app.run(detach=True):
        checks = job.remote()
    subprocess.run(['modal','volume','get',NAME,'seed17',str(dest)],check=True)
    for name,digest in checks.items():
        assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest


if __name__=='__main__':
    main()
