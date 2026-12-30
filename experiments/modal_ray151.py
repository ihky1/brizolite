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

NAME = 'brizolite-nova151-17c'
volume = modal.Volume.from_name(NAME,create_if_missing=True)


def remote(resume):
    with tempfile.TemporaryDirectory() as work:
        for name in ('/tokens.zip','/source.zip'):
            with ZipFile(name) as f:
                f.extractall(work)
        (Path(work)/'base/model.safetensors').symlink_to('/qwen.safetensors')
        out = Path('/output/finish')
        if resume:
            parent = Path('/output/seed17')
            assert (parent/'foundation.safetensors').stat().st_size==4599304
            assert json.loads((parent/'review.json').read_text())['retained']==865
            assert (parent/'teacher.json').read_bytes()==(Path(work)/'reviewed.json').read_bytes()
            (Path(work)/'resume.safetensors').symlink_to(parent/'foundation.safetensors')
        subprocess.run([sys.executable,'-u','-m','experiments.ray_v151'],cwd=work,
                       env={**os.environ,'NOVA_OUTPUT':str(out)},check=True)
        checks = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()}
        (out/'checksums.json').write_text(json.dumps(checks,indent=2))
        volume.commit()
        return checks


def main():
    if os.getenv('MODAL_ZERO_SPEND_CONFIRMED')!='yes':
        raise SystemExit('Free credit budget and zero cap required')
    resume = os.getenv('NOVA151_RESUME')=='yes'
    root = Path('runs/ray151')
    base = Path('runs/ray12/base')
    dest = root/'finish'
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(root/'resume.zip','w') as z:
        z.write('checkpoints/ray-v15.1/teacher.json','reviewed.json')
        z.write('experiments/ray151_audit.py')
        for key in ('direct','compat'):
            z.write(f'checkpoints/ray-v15/{key}.safetensors',key+'.safetensors')
        for f in ('ray12_data','ray_v12','ray121_data','ray_v121','ray_v144','ray142_teacher','ray_v15','ray151_format','ray15_format','ray_v151'):
            z.write(f'experiments/{f}.py')
        z.write('checkpoints/ray-v15/foundation.safetensors','parent.safetensors')
        for f in ('config','tokenizer','tokenizer_config','generation_config'):
            z.write(base/f'{f}.json',f'base/{f}.json')
    image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('torch==2.8.0','transformers==4.57.3','safetensors==0.6.2','numpy==2.2.6')
             .add_local_file(root/'resume.zip','/source.zip')
             .add_local_file(root/'hypotheses.zip','/tokens.zip')
             .add_local_file(base/'model.safetensors','/qwen.safetensors'))
    app = modal.App('brizolite-nova151-resume')
    job = app.function(image=image,gpu='H100',cpu=6,memory=32768,timeout=1000,retries=0,
                       volumes={'/output':volume},max_containers=1,serialized=True)(remote)
    with modal.enable_output(),app.run(detach=True):
        checks = job.remote(resume)
    subprocess.run(['modal','volume','get',NAME,'finish',str(dest)],check=True)
    for name,digest in checks.items():
        assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest


if __name__=='__main__':
    main()
