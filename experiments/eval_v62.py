"""Re-evaluate the v6.1 baseline and three matched continuations."""
from experiments.eval_v61 import evaluate
from experiments.v62 import BASE, OUT

VERSIONS = {"v61":BASE, "mixed":OUT/"mixed", "balanced":OUT/"balanced", "v62":OUT/"tables"}

if __name__=="__main__":
    evaluate(VERSIONS, BASE, OUT, "v61", "v62", extra=True)
