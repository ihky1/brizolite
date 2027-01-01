"""Separate changes in answer, confidence and margin from top-one correctness."""
from experiments.ray162_data import ROOT,OUT,read,np,json,ZipFile,sha256


def audit():
    with ZipFile(ROOT/'tokens.zip') as archive:
        raw = archive.read('meta.json')
    assert sha256(raw).hexdigest()==read(OUT/'data.json')['hashes']['meta.json']
    info = json.loads(raw)
    widths = np.array(info['widths'][-5080:])
    scores = read(OUT/'predictions.json')
    mask = np.arange(6)[None]>=widths[:,None]
    z = {k:np.where(mask,-1e5,np.array(scores[k])) for k in ('gold','adaptive','nimble','q35')}
    report = {}
    for name,i,j in [('fresh',0,640),('retention',640,3840),('mosaic',4480,5080)]:
        report[name] = {}
        for a,b in [('nimble','gold'),('adaptive','gold'),('q35','gold'),('nimble','q35'),('nimble','adaptive')]:
            left,right = z[a][i:j],z[b][i:j]
            before = np.sort(right,axis=1)
            diff = np.where(mask[i:j],np.nan,left-right)
            spread = np.nanmax(diff,axis=1)-np.nanmin(diff,axis=1)
            report[name][a+'-'+b] = dict(changed=int((left.argmax(1)!=right.argmax(1)).sum()),
                median_initial_margin=float(np.median(before[:,-1]-before[:,-2])),
                median_max_relative_logit_change=float(np.median(spread)))
    (OUT/'diagnostics.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    audit()
