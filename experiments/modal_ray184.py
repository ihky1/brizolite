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

NAME = 'brizolite-pulsar184-184a'
volume = modal.Volume.from_name(NAME,create_if_missing=True)


def remote():
    with tempfile.TemporaryDirectory() as work:
        for name in ('/tokens.zip','/source.zip'):
            with ZipFile(name) as f:
                f.extractall(work)
        out = Path('/output/seed184')
        subprocess.run([sys.executable,'-u','-m','experiments.ray_v184'],cwd=work,
                       env={**os.environ,'NOVA_OUTPUT':str(out)},check=True)
        checks = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()}
        (out/'checksums.json').write_text(json.dumps(checks,indent=2))
        volume.commit()
        return checks


def main():
    if os.getenv('MODAL_ZERO_SPEND_CONFIRMED')!='yes':
        raise SystemExit('Free credit budget and zero cap required')
    root = Path('runs/ray184')
    dest = root/'verified'
    if dest.exists():
        raise FileExistsError(dest)
    with ZipFile(root/'source.zip','w') as z:

        for f in ('ray12_data','ray_v12','ray121_data','ray_v121','ray_v144','ray142_teacher','ray_v15','ray_v16','ray_v161','ray_v162','ray_v17','ray_v171','ray_v18','prism07_data','prism07_model','ray181_format','ray_v181','ray182_data','ray_v182','ray_v183','ray_v184'):
            z.write(f'experiments/{f}.py')
        for name in ('models.json','data.json'):
            z.write('checkpoints/ray-v18.4/'+name,name)
        parent = Path('checkpoints/ray-v18.3')
        z.write(parent/'checksums.json','prior.json')
        for path in parent.glob('*.safetensors'):
            z.write(path,'prior/'+path.name)
        prior = Path('checkpoints/ray-v18')
        for key in ('base','know'):
            z.write(prior/(key+'.safetensors'),key+'.safetensors')
        for name in json.loads(Path('checkpoints/ray-v18.4/models.json').read_text())['ettin']['files']:
            z.write(Path('.ettin')/name,'ettin/'+name)
    image = (modal.Image.debian_slim(python_version='3.12')
             .pip_install('torch==2.8.0','requests','transformers==5.17.0','peft==0.21.0','accelerate==1.15.0','pillow==12.3.0','numpy==2.2.6')
             .add_local_file(root/'source.zip','/source.zip')
             .add_local_file(root/'tokens.zip','/tokens.zip'))
    app = modal.App('brizolite-pulsar184')
    job = app.function(image=image,gpu='H100',cpu=8,memory=65536,timeout=1700,retries=0,
                       volumes={'/output':volume},max_containers=1,serialized=True)(remote)
    with modal.enable_output(),app.run(detach=True):
        checks = job.remote()
    subprocess.run(['modal','volume','get',NAME,'seed184',str(dest)],check=True)
    for name,digest in checks.items():
        assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest


if __name__=='__main__':
    main()
