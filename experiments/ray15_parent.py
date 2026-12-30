"""Pack the four Nova-14.5 views without passing evaluation labels."""
from experiments.ray15_data import ROOT,BASE,OUT,read,tokens,pad,sha256,json
from transformers import AutoTokenizer


def main():
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    cases = read(ROOT/'external.json')
    ev = pad(tokens(tok,[(ctx,q,v) for t,d,q,opts,y in cases
                         for ctx in (d,'') for v in (opts,opts[::-1])]))
    assert ev.shape==(1280,320)
    raw = ev.tobytes()
    (ROOT/'baseline.bin').write_bytes(raw)
    audit = read(OUT/'data.json')
    audit['baseline_sha256'] = sha256(raw).hexdigest()
    (OUT/'data.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
