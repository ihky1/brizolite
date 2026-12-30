"""Audit exact encoded collisions and reconstruct the frozen test panels."""
from collections import defaultdict, Counter
from experiments.ray14_data import ROOT, OUT, ZipFile, read, np, LIMIT, sha256, json, archived


def audit():
    seen = defaultdict(set)
    data = read(OUT/'data.json')
    local = read(ROOT/'local.json')
    with ZipFile(ROOT/'tokens.zip') as z:
        assert json.loads(z.read('manifest.json'))==data['manifest']
        assert 'blind.y' not in z.namelist()
        for k,m in data['manifest'].items():
            raw = z.read(k+'.bin')
            assert sha256(raw).hexdigest()==m['tokens_sha256']
            a = np.frombuffer(raw,'<i4').reshape(-1,LIMIT)
            if k=='blind':
                blind = a[np.argsort(local['order'])]
                continue
            targets = z.read(k+'.y')
            assert sha256(targets).hexdigest()==m['labels_sha256']
            for group,y in zip(a.reshape(-1,int(k),LIMIT),targets,strict=True):
                for i,row in enumerate(group):
                    seen[row.tobytes()].add(y if k=='1' else int(i==y))
    assert np.array_equal(blind[-1280:],np.concatenate(list(archived())))
    overlap = set(seen).intersection(r.tobytes() for r in blind)
    assert not overlap
    return dict(unique_inputs=len(seen),conflicting_binary_labels=sum(len(v)>1 for v in seen.values()),
                exact_train_test_overlap=len(overlap),widths=Counter(k for t,k,y in local['labels']))


if __name__=='__main__':
    report = audit()
    print(report)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
