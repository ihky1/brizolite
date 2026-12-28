"""Inventory public metadata and bounded train previews. No automatic training."""
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import requests

ROOT = Path("runs/ray96/catalog")
GROUPS = {
 "inference":"stanfordnlp/snli nyu-mll/multi_nli facebook/anli aps/super_glue nyu-mll/glue facebook/wanli allenai/scitail sick stanfordnlp/imdb allenai/strategyqa",
 "reading":"rajpurkar/squad rajpurkar/squad_v2 google/boolq allenai/quoref allenai/ropes allenai/drop allenai/qasc allenai/ai2_arc allenai/openbookqa allenai/sciq allenai/social_i_qa tau/commonsense_qa hotpotqa/hotpot_qa mandarin-bench/quail allenai/quartz allenai/wiqa microsoft/wiki_qa allenai/cosmos_qa allenai/hellaswag Rowan/hellaswag",
 "reasoning":"openai/gsm8k deepmind/math_qa allenai/math_qa allenai/quarel allenai/winogrande allenai/art allenai/prost allenai/physical_iqa google-research-datasets/mbpp google-research-datasets/babi_qa facebook/babi_qa allenai/proofwriter tasksource/folio yale-nlp/FOLIO tasksource/bigbench tasksource/logic2text tasksource/logiqa tasksource/CLUTRR",
 "intent":"PolyAI/banking77 AmazonScience/massive DeepPavlov/clinc_oos google-research-datasets/go_emotions dair-ai/emotion SetFit/20_newsgroups fancyzhx/ag_news Yelp/yelp_review_full fancyzhx/dbpedia_14 cardiffnlp/tweet_eval zeroshot/twitter-financial-news-sentiment mteb/amazon_counterfactual mteb/amazon_reviews_multi SetFit/sst2 SetFit/SentEval-CR",
 "semantic":"google-research-datasets/paws google-research-datasets/paws-x sentence-transformers/stsb sentence-transformers/quora-duplicates sentence-transformers/all-nli mteb/stsbenchmark mteb/sickr mteb/biosses jinaai/negation-dataset tasksource/PAWS",
 "retrieval":"allenai/scifact BeIR/scifact BeIR/fiqa BeIR/nfcorpus BeIR/arguana BeIR/hotpotqa BeIR/quora BeIR/fever BeIR/trec-covid BeIR/dbpedia-entity BeIR/scidocs BeIR/nq BeIR/cqadupstack-android facebook/kilt_tasks fever/fever colbertv2/lotte",
 "multilingual":"facebook/xnli google-research-datasets/xquad google-research-datasets/tydiqa facebook/flores CohereForAI/aya_dataset google-research-datasets/wikiann eriktks/conll2003 uonlp/CulturaX",
 "action":"google-research-datasets/taskmaster1 google-research-datasets/schema_guided_dialogue Salesforce/dialogstudio Salesforce/xlam-function-calling-60k glaiveai/glaive-function-calling-v2 HuggingFaceH4/ultrafeedback_binarized HuggingFaceH4/ultrachat_200k OpenAssistant/oasst1 microsoft/orca-math-word-problems-200k"}
# Public archive only, no gated data. Explicitly exclude unreviewed sources from training.
def query(url,**params):
    r = requests.get(url,params=params,timeout=18,stream=True)
    r.raise_for_status()
    buf = bytearray()
    for chunk in r.iter_content(65536):
        buf.extend(chunk)
        if len(buf)>4_000_000:
            raise ValueError("metadata too large")
    return json.loads(buf)


def inspect(item):
    group,repo = item
    name = ROOT/(repo.replace("/","_")+".json")
    if name.exists():
        return json.loads(name.read_text())
    out = dict(group=group,repo=repo)
    try:
        data = query("https://huggingface.co/api/datasets/"+repo)
        out.update(repo=data["id"],revision=data["sha"],license=(data.get("cardData") or {}).get("license","unknown"),
                   gated=data.get("gated",False),url="https://huggingface.co/datasets/"+data["id"])
        if out["gated"]:
            raise ValueError("gated")
        splits = query("https://datasets-server.huggingface.co/splits",dataset=data["id"])["splits"]
        choices = [s for s in splits if s["split"]=="train"]
        out["configs"] = [s["config"] for s in choices][:50]
        if choices:
            config = choices[0]["config"]
            preview = query("https://datasets-server.huggingface.co/first-rows",dataset=data["id"],config=config,split="train")
            blob = json.dumps([r["row"] for r in preview["rows"][:50]],ensure_ascii=False).encode()
            name.with_suffix(".sample").write_bytes(blob)
            out.update(config=config,n=min(50,len(preview["rows"])),sha256=sha256(blob).hexdigest(),
                       columns=[f["name"] for f in preview["features"]])
    except (requests.RequestException,KeyError,ValueError,TypeError) as e:
        out["status"] = str(e)[:70]
    name.write_text(json.dumps(out))
    return out


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(inspect,[(g,r) for g,rs in GROUPS.items() for r in rs.split()]))
    valid = {r["repo"]:r for r in rows if r.get("revision")}
    Path("docs/RAY_DATA.json").write_text(json.dumps(list(valid.values()),indent=2)+"\n")
    print(len(rows),len(valid),sum(bool(r.get("n")) for r in valid.values()))
