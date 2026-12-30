# Getting started with brizolite

[Try Ray](#cli) · [Set up the repository](#quickstart) · [Playground](#playground) · [Inspector](#nano-inspector)

The quickest way to try Ray is the command line. The Playground and Inspector run from a local checkout and use separate research checkpoints.

## CLI

Install with [uv](https://docs.astral.sh/uv/) without cloning the repository.

```sh
uv tool install --python 3.12 https://raw.githubusercontent.com/ihky1/brizolite/main/releases/brizolite-6.5.0-py3-none-any.whl
brizolite "My headphones arrived broken. Could you send another pair?" "What does the customer want?" Replacement Refund
```

Run `brizolite` without arguments for an interactive session. Type English text, a question and optional answers separated by `|`.
Press Enter for Yes/No. A blank text ends the session. For repeated queries,
the interactive session keeps the model loaded.

```sh
brizolite "The gate is locked. The door is unlocked." "Is the gate locked?"
brizolite "The lamp is on." "What is the lamp status?" On Off
brizolite --json --model 6.3 "The soup is hot." "Is the soup cold?"
```

The default is Nano v6.5 Semantic Joint 17M, seed 17. Yes/No scores use the checkpoint’s calibrated temperature. On first use, the CLI downloads
the pinned Ettin base from Hugging Face and the tuned parameters from GitHub,
checks SHA-256 and caches them under `~/.cache/brizolite`. Set `BRIZOLITE_HOME`
to change this directory. Input stays on your machine. Use `brizolite --download`
to prepare the cache and `brizolite --offline` to require local inference assets.
The model scores 2–8 answers. Use `--type score` for ordinal options. Each
text + question + candidate must fit within 128 tokens. Scores can be confidently
wrong. [Review the v6.5 tests and limitations](NANO_V65.md).

## Quickstart

Run from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
```

### Python example with an early model

The first run downloads a pinned revision of [Ettin 17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m/tree/987607455c61e7a5bbc85f7758e0512ea6d0ae4c). Pass `path=".ettin"` to use a local copy.

```python
from brizolite.v3 import NanoV3

model = NanoV3("reader").restore("checkpoints/nano-v3/reader-17.safetensors")
state = "Please do not refund me. Send me a replacement."

def ask(text):
    return dict(type="noul", instructions=text,
                criteria={"true": "Yes", "false": "No"}, open_set=False)

answers = model.predict(state, {
    "refund": ask("Does the author ask for a refund?"),
    "replace": ask("Does the author ask for a replacement?"),
})
for key, probabilities in answers.items():
    print(key, round(probabilities["true"], 3))
```

The example above is a **failure case**. Reader v3 (seed 17) assigns both requests a probability near 1.0, missing the negation. [Compare both phrasings across all checkpoints](../checkpoints/nano-v3/example.json).

Each answer is a distribution over caller-defined IDs. For an open choice, `__null__` represents the possibility that no listed option fits. The model accepts English text and short inputs. **Research preview** — probabilities can be overconfident on unseen tasks.

## Playground

Run `.venv/bin/python -m playground` from the repository root and open [Playground](http://127.0.0.1:8766/). Use `--port 8767` for another local port. Requires local Ettin, Ray v9 Executor and v9.2 and v9.3 Parsers seed 17, and the Prism v0.7–0.10 inference checkpoints. The first request loads the models.

Race uses Ray v9.3 to parse the finish rule. The game maps predicted places to racers. Detective and Your text use local `checkpoints/ray-v8.3/ray-17.safetensors` for binary questions and passage ranking. Checkup runs eight fixed examples without the game aliases. Scores are illustrative. Timings exclude loading and HTTP. User text stays on localhost.

Pick a vial and a volume rank. Try `finish first or third`. Prism predicts each legal pour or drain. Ray decodes the English rule, and the app checks it against predicted ranks. The first matching action is highlighted, preferring pours. Ties in volume favor earlier letters. The simulator executes your choice independently. Compare the result, undo, or try another chamber. Best move counts for the six original goals stay in your browser.

The English and Ukrainian interfaces share the same English rule input. Phrases compares v9.2 and v9.3 directly on two English rules. Vials uses v9.3 without phrase substitution. Inspect the decoded ranks before playing. This is a one-step ranking game, and both models can make mistakes.

## Nano Inspector

From the repository root, after installing the [dependencies](#quickstart), run
`python -m inspector` and open [localhost:8765](http://127.0.0.1:8765).
The interface defaults to English. Select UA for Ukrainian. Add answers with Enter or + and remove them with ×. Use English examples for these checkpoints.
The app uses local `.ettin` weights if present, otherwise the pinned Hugging Face model.

Compare two checkpoints on the same closed set of 2–8 answers. The last
number in each selector is the training seed. v5 NLL is the matched control.
Switch A/B to inspect the actual token IDs, 256- or 512-dimensional vectors, attention
rows, logits and probabilities. For Reader, Cross A/B are its two learned
queries per candidate. Attention alone cannot establish why a decision changed.
Click a word to rerun both predictions without it.

The time shown covers one CPU `predict()` call, including tokenization.
It excludes model loading and the separate diagnostic forward pass.
Treat it as a single observation. Joint has a 128-token limit per combined
candidate, Reader and Pooled apply the limit separately to each input block.
