"""Small, local probes. No reference labels are sent to the models."""
from functools import lru_cache
from time import perf_counter


@lru_cache(maxsize=1)
def semantic():
    import torch
    from experiments.v83 import Semantic
    torch.set_num_threads(3)
    return Semantic().restore(17)


def decide(data, load_rules):
    task = data["task"]
    question = data["question"]
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 120:
        raise ValueError()
    if task == "rank":
        ray, _ = load_rules()
        start = perf_counter()
        mask, _ = ray.infer([question.strip()])[0]
        answer = [i+1 for i in range(4) if (mask or 0) & (1 << i)]
        return dict(places=answer, ms=(perf_counter()-start)*1000)
    docs = data["docs"]
    if (task not in ("classification", "ranking") or not isinstance(docs, list)
            or len(docs) != (1 if task == "classification" else 3)
            or any(not isinstance(s, str) or not 1 <= len(s.strip()) <= 300 for s in docs)):
        raise ValueError()
    model = semantic()
    start = perf_counter()
    scores = model.score([s.strip() for s in docs], [question.strip()]*len(docs), task)
    return dict(scores=scores, ms=(perf_counter()-start)*1000)
