# Nano v4 training data and attribution

This recipe keeps the [Nano v3 generator](../../brizolite/criteria.py) and
[original corpus](../nano/) intact. The original and rule-generated rows
use the project's Apache-2.0 licence. The external examples below retain
their [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/).
Keep this notice with any redistribution of the mixed files.

- [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data)
  by PolyAI, [dataset card and licence](https://huggingface.co/datasets/PolyAI/banking77).
  See Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*
  (2020). We sample 8,000 training and 500 official test queries, strip outer
  whitespace, render underscores as spaces in intent names, and randomly
  position the correct intent beside one uniformly sampled incorrect intent.
  This two-way task is easier than classifying all 77 intents.
- Dimitrios Kotzias (2015), [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604),
  UCI Machine Learning Repository. See Kotzias, Denil, de Freitas and Smyth,
  *From Group to Individual Labels Using Deep Features*, KDD 2015.
  We trim whitespace and render the original binary labels as Positive
  or Negative. For Amazon, IMDb and Yelp separately, we reserve 50 examples
  per class and train on 340 per class. This is our split.

Both samples favor short texts (up to 135 characters for queries, 165 for
reviews). We exclude exact matches after lowercasing and stripping characters
outside a–z and 0–9. This does not exclude semantic near-duplicates.
The official banking test pool is reserved before training selection.
No remote labelling service receives the texts.

## Rebuild locally from the project root

Use the Python 3.12 environment from the [README](../../README.md).
The [builder](../../brizolite/corpus_v4.py) verifies SHA-256 for each input.
The BANKING77 revision is pinned and byte-checked against the training inputs.

```sh
mkdir -p runs/v4/raw
curl -fsSL 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip' -o runs/v4/raw/reviews.zip
for split in train test; do
  curl -fsSL "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/9d081458ff52e53cf7e848f414e6e9344e4e6696/banking_data/$split.csv" -o "runs/v4/raw/$split.csv"
done
python -m brizolite.corpus_v4
```

| Generated file | Rows | SHA-256 |
|---|---:|---|
| runs/v4/train.jsonl | 50,000 | af06939f62d52b28de70e066362198a3a57692aa21aca62fe84d1d8be26b57f6 |
| runs/v4/real.jsonl | 800 | 18917e7daa355f9e2f2cc3edd2f0e20cdd84992ce35cf99dff3d2dc8e3290291 |

The data files are local build outputs. Read one physical line at a time
because Unicode line separators inside quoted reviews are valid JSON.
The first 9,960 training records reproduce v3, the next 10,040 are the
licensed samples, and the final 30,000 are generated contrast cases.
Each contrast source has four states crossing two independent facts.
Each state has two question subjects and two polarities, giving 16 records
per source. Randomized clause order and the three clause variants per truth
value vary surface form. The binary rubrics assume complementary outcomes
within each template, for example video or in-person meetings only.
