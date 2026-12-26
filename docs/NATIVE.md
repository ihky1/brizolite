# Native inference on Apple M1

Keep the warm PyTorch path as the reference. Try batched tensor operations
before migrating the host. A Rust host is attractive for embedding Nano in
a native application or serving concurrent requests. Its speed benefit is
unmeasured here.

## Measured v6.6 Joint results

Local CPU, two threads, FP32, seed 17, same 130 short texts per scenario
as v6.2. First 10 requests discarded, 120 timed. Values are median / p95
milliseconds for a whole request including tokenization. No loading, HTTP
or Inspector visualization. One run in fixed order, so small gaps need
replication.

| Backend | One Yes/No question | Eight questions |
|---|---:|---:|
| PyTorch predict | 4.78 / 5.34 | 19.99 / 25.31 |
| PyTorch vectorized pooling and scoring | 4.60 / 5.03 | 18.65 / 20.65 |
| ONNX Runtime CPU via Python | 6.65 / 7.51 | 45.54 / 48.90 |

The prototype combines masked pooling, head, temperature and softmax in a
single graph. The vectorized path also avoids repeated eval calls. All
1,170 decisions matched predict. Maximum probability differences were
5.96e-8 for vectorized PyTorch and 3.13e-5 for ONNX. The ONNX path spent
a median 0.26 ms formatting and tokenizing a single question and 6.43 ms
running the session. Replacing the input code alone leaves almost all the
runtime intact. These numbers characterize this particular CPU configuration.

## Where Rust could help

1. Keep one model loaded. For a CLI called from a loop, compare cold
   processes with a long-running worker over stdin or a Unix socket.
2. For a Rust client, reuse the existing [Rust tokenizer](https://github.com/huggingface/tokenizers)
   and the exact candidate rendering in brizolite.nano. Use [ort](https://docs.rs/ort/latest/ort/)
   or the C++ runtime for the graph. Use two consecutive rows per question
   in Yes then No order. Reject inputs above 128 tokens per candidate.
   Keep the cache, UTF-8 normalization, answer order and temperature identical.
3. On Apple hardware, separately test [Core ML execution](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html)
   with fixed length buckets. Inspect CPU fallbacks. Measure actual end-to-end
   p95, RSS, cold start and throughput at multiple concurrency levels.
4. Gate adoption on repeated speedups and full-task parity. The current
   prototype covers only closed Yes/No questions in that order. Test long
   inputs, varied batch sizes, ties, UTF-8, and choice/score before rollout.

No Rust binary or Core ML timing is included. Export uses the legacy PyTorch
ONNX tracer. Revalidate dynamic shapes on any dependency upgrade.
Reproduce after running the v6.6 report with the following additional packages
in an isolated environment.

```sh
uv pip install onnx==1.19.1 onnxruntime==1.23.2
python -m experiments.native66
```

[Raw timing data](../checkpoints/nano-v6.6/native.json)
