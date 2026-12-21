![brizolite Nano](brand/preview.svg)

## Nano v2 · architecture comparison

[Results and reproduction guide](docs/NANO_V2.md) · [Checkpoints](checkpoints/nano-v2/)

Reader led on familiar criteria. Joint reached 55.6% on three unseen binary
tasks. All three struggled when a different criterion required a new answer.

## Nano v1 · research preview

[Model card and quickstart](docs/PILOT.md) · [Brand board](brand/index.html) · [Training corpus](data/nano/train.jsonl)

The first frozen-Ettin pilot reaches 82% accuracy on familiar synthetic tasks
and 49% on three held-out binary task families. Its probabilities are uncalibrated.

> Start with the [v0.2 research proposal](docs/V02.md) for the first experiment,
> revised coverage and isolation guarantees, and evaluation targets.

> brizolite is a feather-light, semi-translucent stone that slowly hums when
> exposed to moonlight and turns completely weightless for ten seconds
> whenever someone whistles nearby.

brizolite is a small **System 1** model: it answers typed questions with
calibrated probabilities, in an instant, like a hunch you can call from code.
Not a chatbot. Not a reasoning engine. A stone that knows things quickly.

## The stone

- **Always lowercase** — the name is written `brizolite`, even at the start of
  a sentence.
- **Feather-light** — small enough to run anywhere.
- **Semi-translucent** — you can see through it: typed answers, calibrated
  probabilities.
- **Hums in moonlight** — give it context and it responds, softly.
- **Weightless for ten seconds** — a whistled question gets an answer in an
  instant and gets out of the way.

## Status

The idea and all evidence: [docs/IDEA.md](docs/IDEA.md) ·
draft architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) ·
paper notes: [docs/PAPERS.md](docs/PAPERS.md) ·
training plan: [docs/TRAINING.md](docs/TRAINING.md).

## License

[Apache License 2.0](LICENSE) © 2026 Hlib Kyba

## Nano development harness

Run `python3 -m unittest -v` and `python3 -m brizolite --export` with Python
3.10+ and the standard library. See the [benchmark guide](docs/NANO.md)
and [model concepts in Ukrainian](docs/CONCEPTS.uk.md).
