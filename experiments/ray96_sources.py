"""Bounded train-only download for offline inspection. No remote code or evaluation splits."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import requests
import pyarrow.parquet as pq
from experiments.ray96_catalog import query

ROOT = Path("runs/ray96/train")
ALLOW = """stanfordnlp/snli rajpurkar/squad rajpurkar/squad_v2 google/boolq allenai/ropes
allenai/qasc allenai/ai2_arc tau/commonsense_qa allenai/quartz openai/gsm8k
PolyAI/banking77 google-research-datasets/go_emotions jinaai/negation-dataset
zeroshot/twitter-financial-news-sentiment mteb/amazon_counterfactual
microsoft/orca-math-word-problems-200k tasksource/bigbench""".split()


EXTRA = """anachronisms analogical_similarity analytic_entailment auto_categorization
bridging_anaphora_resolution_barqa causal_judgment cause_and_effect color
conceptual_combinations contextual_parametric_knowledge_conflicts date_understanding
disambiguation_qa discourse_marker_prediction english_proverbs entailed_polarity
epistemic_reasoning evaluating_information_essentiality fact_checker fantasy_reasoning
formal_fallacies_syllogisms_negation goal_step_wikihow implicatures implicit_relations
intent_recognition irony_identification key_value_maps known_unknowns list_functions
logic_grid_puzzle logical_args logical_deduction logical_fallacy_detection logical_sequence
navigate object_counting penguins_in_a_table physics_questions reasoning_about_colored_objects
ruin_names salient_translation_error_detection sentence_ambiguity similar_movies
snarks sports_understanding temporal_sequences tracking_shuffled_objects
understanding_fables word_sorting""".split()


def collect(source):
    repo = source["repo"]
    config = source["config"] if repo!="mteb/amazon_counterfactual" else "en"
    files = source.get("files") or query("https://datasets-server.huggingface.co/parquet",dataset=repo)["parquet_files"]
    matches = [f for f in files if f["config"]==config and f["split"]=="train"]
    if not matches or sum(f["size"] for f in matches)>(5_000_000 if source.get("extra") else 80_000_000):
        print("Skipped",repo)
        return
    result = dict(repo=repo,config=config,metadata_revision=source["revision"],license=source["license"],
                  split="train",files=[],rows=0)
    for entry in matches:
        url = entry["url"]
        if not url.startswith("https://huggingface.co/datasets/"+repo+"/resolve/"):
            raise ValueError("Unexpected host or path")
        out = ROOT/(repo.replace("/","_")+"-"+(config+"-" if source.get("extra") else "")+Path(entry["filename"]).name)
        if not out.exists():
            tmp = out.with_suffix(".part")
            with requests.get(url,timeout=60,stream=True) as resp,tmp.open("wb") as target:
                resp.raise_for_status()
                for chunk in resp.iter_content(65536):
                    target.write(chunk)
                    if target.tell()>entry["size"]:
                        raise ValueError("Size mismatch")
            if tmp.stat().st_size!=entry["size"]:
                raise ValueError("Incomplete file")
            tmp.replace(out)
        metadata = pq.ParquetFile(out).metadata
        result["files"].append(dict(url=url,sha256=sha256(out.read_bytes()).hexdigest(),
                                    local=out.name,bytes=out.stat().st_size,rows=metadata.num_rows))
        result["rows"] += metadata.num_rows
    return result


def safe(source):
    try:
        return collect(source)
    except (requests.RequestException,ValueError,KeyError) as error:
        print("Failed",source["repo"],type(error).__name__)


if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    if shutil.disk_usage(ROOT).free<2_000_000_000:
        raise SystemExit("Insufficient free space")
    sources = json.loads(Path("docs/RAY_DATA.json").read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        out = [x for x in pool.map(safe,[s for s in sources if s["repo"] in ALLOW]) if x]
    Path("docs/RAY_TRAIN.json").write_text(json.dumps(out,indent=2)+"\n")
    print(len(out),sum(x["rows"] for x in out))
    bench = next(s for s in sources if s["repo"]=="tasksource/bigbench")
    files = query("https://datasets-server.huggingface.co/parquet",dataset=bench["repo"])["parquet_files"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        extra = [x for x in pool.map(safe,[dict(bench,config=k,extra=True,files=files) for k in EXTRA]) if x]
    Path("docs/RAY_TASKS.json").write_text(json.dumps(extra,indent=2)+"\n")
    print(len(extra),sum(x["rows"] for x in extra))
