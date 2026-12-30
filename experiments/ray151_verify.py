"""Verify recovered files without importing Modal or submitting a job."""
from experiments.ray151_data import ROOT,OUT,sha256,json
from experiments.ray151_audit import audit
from zipfile import ZipFile


def recover():
    source = ROOT/'finish'
    checks = json.loads((source/'checksums.json').read_text())
    keys = {'foundation.safetensors','compat.safetensors','training.json','predictions.json',
            'review.json','teacher.json'}
    if set(checks)!=keys:
        raise ValueError('Unexpected recovery manifest')
    for name in keys:
        raw = (source/name).read_bytes()
        if sha256(raw).hexdigest()!=checks[name]:
            raise ValueError(name)
    with ZipFile(ROOT/'hypotheses.zip') as archive:
        pairs,counts = audit(json.loads(archive.read('seed.json')),(source/'teacher.json').read_bytes())
    assert len(pairs)==json.loads((source/'training.json').read_text())['pairs']==865
    assert counts==json.loads((source/'review.json').read_text())['counts']
    for name in keys|{'checksums.json'}:
        data = (source/name).read_bytes()
        path = OUT/name
        if path.exists():
            if path.read_bytes()!=data:
                raise ValueError(f'Unexpected file {path}')
        else:
            with path.open('xb') as f:
                f.write(data)
    print('Verified corrected weights, predictions and teacher review')


if __name__=='__main__':
    recover()
