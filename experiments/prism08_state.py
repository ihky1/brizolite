"""Audit the Alchemy executor with gold events and a copy-only baseline."""
import json
from experiments.prism08_data import ROOT, event, volumes
from experiments.prism08_demo import apply_event
from experiments.vprism08 import CKPT


def main():
    scenes = json.loads((ROOT / "test.json").read_text())
    result = {"scenarios": len(scenes), "steps": 0, "changed": 0}
    for arm in ("copy", "gold"):
        final = perfect = correct = 0
        for scene in scenes:
            state = before = volumes(scene["initial_env"])
            path = []
            for instruction in scene["utterances"]:
                after = volumes(instruction["after_env"])
                if arm == "gold":
                    result["steps"] += 1
                    result["changed"] += before != after
                    if state is not None:
                        state = apply_event(state, event(before, after))
                path.append(state == after)
                before = after
            correct += sum(path)
            final += path[-1]
            perfect += all(path)
        result[arm] = dict(correct_states=correct, final=final, full_path=perfect)
    print(result)
    (CKPT / "state.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
