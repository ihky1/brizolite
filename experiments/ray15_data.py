"""Public validation only for the test. Training uses earlier train splits."""
from experiments.ray144_data import (Path,BASE,read,sha256,Random,json,np,ZipFile,
    ZIP_DEFLATED,Counter,reorder,pad,tokens,MAX)
import pyarrow.parquet as pq

ROOT = Path('runs/ray15')
OUT = Path('checkpoints/ray-v15')
SOURCES = {
    'yelp':('fancyzhx/yelp_polarity','bbf1c97a1f0cf005e5aded43839fd814654a1557','unspecified','plain_text/test'),
    'climate':('climatebert/climate_commitments_actions','8a0ef1e0a06b976f143050fbba4c8658f2c7245f','cc-by-nc-sa-4.0','test'),
    'ledgar':('coastalcph/lex_glue','c23fdff1a6bf74e0e1a71cb86f1e781d37da888c','cc-by-4.0','ledgar/test'),
    'social':('allenai/social_i_qa','8835ceb9141d7896d9d968634a9b21ae440e3ec5','unspecified','validation')}


def convert(k,r,labels,rng):
    if k=='yelp':
        return r['text'],'What is the overall sentiment of the review?',['Negative','Positive'],r['label']
    if k=='climate':
        return r['text'],'Does the company describe a climate-related commitment or action?',['No','Yes'],r['label']
    if k=='ledgar':
        gold = labels[r['label']]
        return r['text'],'Which topic best describes this contract clause?',[gold]+rng.sample([v for v in labels if v!=gold],3),0
    return r['context'],r['question'],[r['answer'+c] for c in 'ABC'],int(r['label'])-1


def freeze(tok):
    rng = Random(150)
    old = sum([read(f'runs/ray{i}/external.json') for i in (145,144,143,142,141)],[])
    seen = {d.strip().casefold() for t,d,q,opts,y in old}
    cases = []
    skipped = Counter()
    for k in SOURCES:
        table = pq.read_table(ROOT/(k+'.parquet'))
        labels = json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label'].get('names',[])
        items = table.to_pylist()
        rng.shuffle(items)
        count = Counter()
        for r in items:
            d,q,opts,y = reorder(rng,*convert(k,r,labels,rng))
            if k in ('yelp','climate') and count[opts[y]]>=40:
                continue
            if (not d.strip() or d.strip().casefold() in seen or len(set(v.strip().casefold() for v in opts))!=len(opts)
                    or any(not v.strip() for v in opts) or max(map(len,tokens(tok,[(d,q,opts),(d,q,opts[::-1])])))>220):
                skipped[k]+=1
                continue
            seen.add(d.strip().casefold())
            cases.append([k,d,q,opts,y])
            count[opts[y]]+=1
            if sum(count.values())==80:
                break
        assert sum(count.values())==80,(k,count)
    (ROOT/'external.json').write_text(json.dumps(cases))
    audit = dict(digest=sha256((ROOT/'external.json').read_bytes()).hexdigest(),skipped=skipped,
        sources={k:[*v,sha256((ROOT/(k+'.parquet')).read_bytes()).hexdigest()] for k,v in SOURCES.items()})
    return cases+old,audit


if __name__=='__main__':
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    cases,audit = freeze(tok)
    (OUT/'external.json').write_text(json.dumps(audit,indent=2))
    print(len(cases),audit)
