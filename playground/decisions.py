"""Small, local probes. No reference labels are sent to the models."""
from functools import lru_cache
from time import perf_counter


@lru_cache(maxsize=1)
def semantic():
    import torch
    from experiments.v83 import Semantic
    torch.set_num_threads(3)
    return Semantic().restore(17)


@lru_cache(maxsize=1)
def previous():
    from experiments.ray_v92 import Decomposer
    return Decomposer("parser",17).restore(17)


def decide(data, load_rules):
    task = data["task"]
    question = data["question"]
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 120:
        raise ValueError()
    if task == "compare":
        other = data["other"]
        if not isinstance(other,str) or not 1 <= len(other.strip()) <= 120:
            raise ValueError()
        result = {}
        for version,net in (("9.2",previous()),("9.3",load_rules()[0])):
            result[version] = []
            for phrase in [question,other]:
                mask,program = net.infer([phrase.strip()])[0]
                result[version].append(dict(places=[i+1 for i in range(4) if (mask or 0)&(1<<i)],
                                            program=program))
        return result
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
