"""Ask Nano a question about English text. With no arguments, start a session."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen


ETTIN = {
    "config.json":"7c1465b38440246b9147b4ce3eeafb17077d16537755e30c37a9e7a56fe53cdf",
    "special_tokens_map.json":"ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049",
    "tokenizer.json":"9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1",
    "tokenizer_config.json":"3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2",
    "pytorch_model.bin":"52843bdbf8baf86dda5bdb6e1d19901d95ee9075ee80347b57b85394a4eef0fd",
}
MODELS = {
    "6.3":("95db7f966a818d1b5715bf60354864a58ae30c64","nano","68c7dc46b7f4daca0dd20b32384265afbf8f5bab069fbfb0d4ef03c8473a7f78"),
    "6.4":("e0249f4c2769705a0b2437b47f5dab44c92d683f","binding","90228cb13d2f00fb8766949726929070b3e05d3755b584c004ffd25ce0388598"),
    "6.5":("e2f694484bd340f6a462f49a7196778086663081","semantic","80ff748e5db2ec0314fce002494843b4a0c555aebc0ca3365e2369971c786365"),
}


LOCAL66 = Path(__file__).resolve().parents[1]/"checkpoints/nano-v6.6/full/joint-17.safetensors"


def verified(path,digest):
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()==digest


def fetch(url,path,digest,offline):
    if verified(path,digest):
        return
    if offline:
        raise ValueError(f"{path.name} missing or invalid. Run brizolite --download online.")
    path.parent.mkdir(parents=True,exist_ok=True)
    print(f"Downloading {path.name}…", file=sys.stderr)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
    try:
        with urlopen(url,timeout=60) as response,tmp.open("wb") as target:
            for chunk in iter(lambda:response.read(1024**2), b""):
                target.write(chunk)
        if not verified(tmp,digest):
            raise ValueError(f"Checksum mismatch for {path.name}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def assets(version,offline):
    from .nano import BASE, REV
    home = Path(os.environ.get("BRIZOLITE_HOME","~/.cache/brizolite")).expanduser()
    root = Path(__file__).resolve().parents[1]
    base = root/".ettin"
    if not all(verified(base/k,v) for k,v in ETTIN.items()):
        base = home/REV
        for name,digest in ETTIN.items():
            fetch(f"https://huggingface.co/{BASE}/resolve/{REV}/{name}",base/name,digest,offline)
    if version=="6.6" and LOCAL66.is_file():
        return base,LOCAL66
    commit,arm,digest = MODELS[version]
    relative = f"checkpoints/nano-v{version}/{arm}/joint-17.safetensors"
    path = root/relative
    if not verified(path,digest):
        path = home/f"nano-{version}-{digest[:12]}.safetensors"
        fetch(f"https://raw.githubusercontent.com/ihky1/brizolite/{commit}/{relative}",path,digest,offline)
    return base,path


def ask(model,text,question,options,kind=None):
    if not text.strip() or not question.strip():
        raise ValueError("Text and question are required.")
    answers = [s.strip() for s in options] or ["Yes","No"]
    if not 2<=len(answers)<=8 or "" in answers or len(set(answers))!=len(answers):
        raise ValueError("Give 2 to 8 distinct, non-empty answers.")
    q = dict(type=kind or ("choice" if options else "noul"),instructions=question.strip(),
             criteria={s:s for s in answers},open_set=False)
    scores = model.predict(text.strip(),{"q":q})["q"]
    return dict(answer=max(scores,key=scores.get),scores=scores)


def show(result,as_json):
    if as_json:
        print(json.dumps(result,ensure_ascii=False))
    else:
        print("  ·  ".join(f"{k} {p:.2%}" for k,p in sorted(result["scores"].items(),key=lambda x:-x[1])))


def demonstrate(args):
    from .v7 import Nano7
    if not args.text or args.question or args.answers or args.type or args.download:
        raise ValueError('Use --model 7 --demo "1,2,3=Yes" --demo "3,2,1=No" "2,3,1"')
    def triple(text):
        return tuple(int(x) for x in text.split(","))
    rows = []
    for item in args.demo or []:
        values,_,label = item.partition("=")
        if label.lower() not in ("yes","no"):
            raise ValueError("Each --demo is a,b,c=Yes or a,b,c=No")
        rows.append((triple(values),label.lower()=="yes"))
    base,_ = assets("6.6",args.offline)
    result = Nano7(Path(__file__).resolve().parents[1],base=base).demonstrate(rows,triple(args.text))
    print(json.dumps(result) if args.json else result["answer"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,prog="brizolite")
    parser.add_argument("--version",action="version",version="brizolite 6.5.0")
    parser.add_argument("text",nargs="?")
    parser.add_argument("question",nargs="?")
    parser.add_argument("answers",nargs="*",help="Optional choices, default Yes No")
    versions = [*MODELS,"6.6"] if LOCAL66.is_file() else list(MODELS)
    if LOCAL66.is_file() and (LOCAL66.parents[2]/"nano-v7/rule-17.safetensors").exists():
        versions.append("7")
    parser.add_argument("--demo",action="append",help="v7 example a,b,c=Yes or a,b,c=No (repeat)")
    parser.add_argument("--model",choices=versions,default="6.5",help="Nano version (default 6.5)")
    parser.add_argument("--type",choices=("noul","choice","score"))
    parser.add_argument("--json",action="store_true",help="Machine-readable output for a single question")
    parser.add_argument("--offline",action="store_true",help="Require local weights")
    parser.add_argument("--download",action="store_true",help="Fetch and verify weights, then exit")
    args = parser.parse_args()
    if args.demo and args.model!="7":
        parser.error("--demo requires --model 7")
    if args.model=="7":
        try:
            import torch
            torch.set_num_threads(2)
            return demonstrate(args)
        except (OSError,ValueError) as exc:
            parser.error(str(exc))
    if (args.text is None)!=(args.question is None) or (args.json and args.text is None):
        parser.error('Use brizolite "text" "question" [answers ...]')
    try:
        import torch
        from .v3 import NanoV3
        torch.set_num_threads(2)
        base,path = assets(args.model,args.offline)
        if args.download:
            print(f"Nano {args.model} ready at {path}")
            return
        model = NanoV3("joint",str(base)).restore(path)
        if args.text is not None:
            show(ask(model,args.text,args.question,args.answers,args.type),args.json)
            return
        print(f"Nano {args.model} · Joint 17M · English · blank text exits")
        while text := input("Text › ").strip():
            question = input("Question › ")
            options = input("Answers [Yes / No] or separate with | › ").strip()
            try:
                show(ask(model,text,question,options.split("|") if options else [],args.type),False)
            except ValueError as exc:
                print(exc,file=sys.stderr)
    except (EOFError,KeyboardInterrupt):
        return
    except (OSError,ValueError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
