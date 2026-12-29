"""Repack only audited non-MARCO slices. No validation inputs in the bundle."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json
import numpy as np

ROOT = Path('runs/ray10')


def pack():
    from transformers import AutoTokenizer
    a,b = [AutoTokenizer.from_pretrained(p,local_files_only=True) for p in ('.ettin','runs/ettin68')]
    assert a.get_vocab()==b.get_vocab() and a.all_special_ids==b.all_special_ids
    ROOT.mkdir(exist_ok=True,parents=True)
    sections = {}
    with ZipFile(ROOT/'data.zip','w',ZIP_DEFLATED,compresslevel=1) as out:
        digest = sha256()
        with out.open('train.bin','w') as stream:
            for file,key,manifest,ranges in [
                ('runs/ray83/data.zip','train.bin','manifest.json',[(0,1280000)]),
                ('runs/ray82/extra.zip','extra.bin','extra.json',[(0,200000),(1500000,1700000),
                                                                (3000000,3200000),(4500000,4620000)])]:
                with ZipFile(file) as z:
                    blob = z.read(key)
                    checksum = sha256(blob).hexdigest()
                    assert checksum==json.loads(z.read(manifest))['sha256']
                    sections[file] = dict(digest=checksum,ranges=ranges)
                    data = np.frombuffer(blob,'<u2').reshape(-1,114)
                    for lo,hi in ranges:
                        x = data[lo:hi]
                        assert len(x)==hi-lo and x[:,-1].max()==1
                        stream.write(x.tobytes())
                        digest.update(x)
                    del x,data,blob
        with ZipFile('runs/ray97/data.zip') as z:
            rules = z.read('rows.json')
        assert sha256(rules).hexdigest()=='e90bff42ea4807ddfcfa44f84b5888deb42df6c8d1292c1d4e3ef4eb8924bb02'
        out.writestr('rows.json',rules)
        out.writestr('manifest.json',json.dumps(dict(sections=sections,sha256=digest.hexdigest())))


if __name__=='__main__':
    pack()
