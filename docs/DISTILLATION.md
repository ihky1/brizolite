# Distilling decision skills into Ray

## Scale and choice of teacher

[OpenJev 2](https://huggingface.co/openjev/OpenJev-2) reports a Qwen4
35B-A3B backbone, about 3B active per token. This is a different computation
and task contract from a 16.84M bidirectional encoder over four ranks.
Parameter counts do not measure matched quality. The repository metadata
at 1018fd8763e246e58ebe42a387eb40196ff94eae lists CC BY-NC 4.0. Keep it
out of a commercial training lineage pending rights review. Check each
artifact separately, including data, adapters and derived labels.

| Candidate | Snapshot | Intended role |
|---|---|---|
| [Qwen3 4B Instruct 2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | cdbee75f17c01a7cc42f958dc650907174af0554 | First non-thinking teacher. 4.02B parameters, about 8 GB of BF16 weights before cache and runtime. |
| [OLMo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc | Independent check of hard cases and transfer between families. |
| [Ministral 3 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512) | d2ff65a33fc5f72d77a65a2bc366feefd44ca320 | Later comparison using a separate compatible FP8 runtime. |

These three model cards list Apache 2.0. That metadata alone does not clear
the text used to produce training labels. None of their weights were used
in v9.6. No external teacher accuracy, time or GPU cost has been measured.

## Pilot before scale

1. Use [the offline adapter](../experiments/ray96_teacher.py) with a pinned,
   locally cached snapshot. Start with 128 synthetic **train** examples.
   Send four yes/no questions, one per rank, twice with answer letters
   reversed. A/B conditional probabilities are a proxy. Measure invalid
   free responses and label sensitivity separately before deployment.
   Record the teacher revision, prompt digest and per-bit uncertainty.
   Keep the gold label. Remove teacher supervision if any rank is wrong or
   order sensitivity exceeds 0.15. Audit rejected examples as well.
2. On held-out training development data, compare the teacher to deterministic
   truth tables, the student's own predictions and a lexical baseline.
   Require accuracy by family, accepted coverage, calibration and elapsed
   seconds. Use a separate blind human panel for the student. Never distill
   test questions, benchmark feedback or unlicensed hosted API outputs.
3. At equal student steps, compare gold-only training, v9.4 token targets,
   Qwen answer probabilities, and verified teacher paraphrases. For Ray use
   binary cross entropy on the direct head's four logits against aligned
   probabilities. Keep program supervision from the generator. Apply teacher
   loss only where it improves on gold-only development performance. Save
   the source and hashing manifest so all arms can be reconstructed.
4. For domain transfer, ask for candidate rewrites with explicit entities,
   operator and scope. Verify masks by executing the supplied structure
   and independently review language equivalence. Symbolic agreement alone
   cannot establish that the generated phrase means the same thing. Preserve
   negative pairs that differ by one condition. Reject ambiguous examples.

[Distilling Step-by-Step](https://arxiv.org/abs/2305.02301) motivates testing
intermediate supervision. Here the intermediate labels are entities and
operations. Results from that paper do not predict the gain for Ray.
The key experiment is whether a better teacher improves unseen semantics at
matched cost. Run the same verified corpus through 17M and 68M before
investing in a much larger student.

The adapter was unit-tested on synthetic logits only. It never fetches a
model. It records teacher labels for a future experiment and does not
train a student. A full pilot needs cached weights, a compatible runtime
and a fresh check of the free-credit budget.
