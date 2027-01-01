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

NAME = 'brizolite-nova162-17b'
volume = modal.Volume.from_name(NAME,create_if_missing=True)


def remote():
    with tempfile.TemporaryDirectory() as work:
        for name in ('/tokens.zip','/source.zip'):
            with ZipFile(name) as f:
                f.extractall(work)
        out = Path('/output/seed17')
        subprocess.run([sys.executable,'-u','-m','experiments.ray_v162'],cwd=work,
                       env={**os.environ,'NOVA_OUTPUT':str(out)},check=True)
        checks = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()}
        (out/'checksums.json').write_text(json.dumps(checks,indent=2))
        volume.commit()
        return checks


def main():
    if os.getenv('MODAL_ZERO_SPEND_CONFIRMED')!='yes':
        raise SystemExit('Free credit budget and zero cap required')
    root = Path('runs/ray162')
    base = Path('runs/ray12/base')
    dest = root/'verified'
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(root/'source.zip','w') as z:

        for f in ('ray12_data','ray_v12','ray121_data','ray_v121','ray_v144','ray142_teacher','ray_v15','ray_v16','ray_v161','ray_v162'):
            z.write(f'experiments/{f}.py')
        for name in ('models.json','ray4B.safetensors','checksums.json'):
            z.write('checkpoints/ray-v16/'+name,name)
        z.write('checkpoints/ray-v16.1/gold.safetensors','gold.safetensors')
        z.write('checkpoints/ray-v16.1/checksums.json','prev.json')
        for folder in ('nimble','q35'):
            for file in (root/folder).iterdir():
                if file.suffix in ('.json','.jinja'):
                    z.write(file,folder+'/'+file.name)
        for name in ('data.json','teachers.json'):
            z.write('checkpoints/ray-v16.2/'+name,name)
        for f in ('config','tokenizer','tokenizer_config','generation_config'):
            z.write(base/f'{f}.json',f'base/{f}.json')
    image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('torch==2.8.0','requests','transformers==5.17.0','peft==0.21.0','accelerate==1.15.0','pillow==12.3.0','numpy==2.2.6')
             .add_local_file(root/'source.zip','/source.zip')
             .add_local_file(root/'tokens.zip','/tokens.zip'))
    app = modal.App('brizolite-nova162')
    job = app.function(image=image,gpu='H100',cpu=6,memory=49152,timeout=1100,retries=0,
                       volumes={'/output':volume},max_containers=1,serialized=True)(remote)
    with modal.enable_output(),app.run(detach=True):
        checks = job.remote()
    subprocess.run(['modal','volume','get',NAME,'seed17',str(dest)],check=True)
    for name,digest in checks.items():
        assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest


if __name__=='__main__':
    main()
