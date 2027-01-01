"""Audit the exact packed sequences without publishing prompts."""
from experiments.ray161_data import np,ZipFile,ROOT,OUT,json,sha256,read


def audit():
    spec = read(OUT/'data.json')
    with ZipFile(ROOT/'tokens.zip') as archive:
        def checked(key):
            raw = archive.read(key)
            assert sha256(raw).hexdigest()==spec['hashes'][key]
            return raw
        meta = json.loads(checked('meta.json'))
        ids = np.frombuffer(checked('direct.bin'),'<i4')
    n,c,t = meta['splits']
    assert len(meta['labels'])==n+c and len(meta['lengths'])==n+c+t
    offsets = np.cumsum([0]+meta['lengths'])
    assert offsets[-1]==len(ids)
    def prompts(i,j):
        return {sha256(ids[a:b]).digest() for a,b in zip(offsets[i:j],offsets[i+1:j+1])}
    train,cal,fresh,prior = (prompts(i,j) for i,j in [(0,n),(n,n+c),(n+c,n+c+640),(n+c+640,n+c+t)])
    result = dict(unique_train=len(train),unique_cal=len(cal),unique_fresh=len(fresh),
                  train_cal=len(train&cal),train_fresh=len(train&fresh),cal_fresh=len(cal&fresh),
                  train_prior=len(train&prior),cal_prior=len(cal&prior),fresh_prior=len(fresh&prior))
    print(result)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    audit()
