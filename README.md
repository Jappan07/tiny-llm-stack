# tiny-llm-stack

A small language model and the server that runs it, built from the basic parts: tokeniser, transformer, training loop, KV cache, continuous batching, int8 quantisation and a streaming HTTP API. PyTorch provides tensors and gradients; everything above that is in this repo, in under 800 lines.

It trains on a laptop in about 8 minutes, on Python's own standard library source, so there is no dataset to download.

| Stage | Status |
|---|---|
| 1. Model: tokeniser, transformer, training | Built |
| 2. Server: KV cache, continuous batching, int8, streaming | Built. Not yet compared with vLLM, which needs a rented GPU |
| 3. Fine-tune an open coding model, then reinforcement learning with passing tests as the reward | Not started |
| 4. Serve from several machines and survive losing one | Not started |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
pytest                        # 26 tests, a few seconds
python -m tiny_llm.train      # writes checkpoints/model.pt
python -m tiny_llm.server     # http://127.0.0.1:8000
```

```bash
curl -N localhost:8000/generate -d '{"prompt": "def read_file(path):\n    ", "max_tokens": 80, "stream": true}'
```

## Results

Apple M4 laptop, 16 GB, PyTorch 2.16, float32.

**Training.** 5.1M parameters, 2.9M training tokens. Loss on 44 files the model never saw fell from 6.95 to 2.59 in 1,200 steps ([log](results/train.json)). It writes text that looks like Python, with real indentation and docstrings, but not code that works. That is expected at this size.

**Serving.** Tokens per second, median of 3 runs with the slowest and fastest in brackets. Rows one and two run 12 requests; the others run 48.

| Setup | GPU (MPS) | CPU |
|---|---|---|
| No cache, one request at a time | 453 (441–473) | 234 (157–295) |
| KV cache, one at a time | 472 (441–489) | 765 (723–784) |
| Static batching, 16 slots | 2,411 (1,944–2,620) | 2,507 (1,661–2,576) |
| Continuous batching, 16 slots | 2,586 (2,365–2,718) | 2,724 (2,581–3,125) |
| Continuous batching, 32 slots | 3,056 (3,032–3,399) | 3,500 (3,025–3,942) |
| Continuous batching, 16 slots, int8 | 2,280 (1,786–2,564) | 2,428 (1,947–2,589) |

What this shows:

- **Batching matters most.** 32 slots gives 6.5x the throughput of one request at a time on the GPU, and 4.6x on the CPU.
- **The KV cache depends on text length and model size.** In this test it is about 3x faster on the CPU (3.3x in the table, mostly 2.8x to 3.1x in reruns) and makes no real difference on the GPU. The table below shows why.
- **Continuous batching did not clearly beat static batching.** The medians are higher, but the ranges overlap. This test sends every request at once; it should matter more when requests arrive over time, which is not measured yet.
- **Int8 cuts weights from 20.3 MB to 5.9 MB** with held-out loss unchanged (2.5857 to 2.5858). It is not faster, because weights are turned back into floats before use.

**When the KV cache pays off.** Milliseconds for the model to produce one token, without → with the cache:

| Text length | 5M model, CPU | 5M model, GPU | 86M model, GPU |
|---|---|---|---|
| 32 tokens | 1.27 → 0.98 | 1.44 → 1.32 | 5.97 → 4.77 |
| 128 tokens | 3.05 → 1.04 | 1.75 → 1.37 | 11.29 → 5.21 |
| 256 tokens | 6.22 → 1.10 | 2.85 → 1.45 | 21.58 → 5.58 |

On the GPU, the small model takes nearly the same time for 32 tokens as for 128, so there is little for the cache to save. At 256 tokens it is about 2x faster, and with a larger model 3x to 4x. The speed test above mostly uses shorter texts.

Repeat with `python bench.py` and `python bench.py --device cpu --out results/bench-cpu.json`, and the cache table with `python bench_cache.py`. Speeds move between runs, more so if the machine is busy. Raw numbers are in [results](results).

## How it works

- [`tokenizer.py`](tiny_llm/tokenizer.py): byte-level BPE. Training only revisits words that contain the merged pair, so it takes seconds.
- [`model.py`](tiny_llm/model.py): decoder with RoPE, RMSNorm and SwiGLU. The cache gives each sequence its own slot and position.
- [`engine.py`](tiny_llm/engine.py): the batching loop. A finished request frees its slot at once for the next one.
- [`quant.py`](tiny_llm/quant.py): int8 weights with one scale per output row.
- [`server.py`](tiny_llm/server.py): HTTP API on the standard library. If a streaming client disconnects, its slot is freed.

The most useful test checks that batching never changes an answer: 17 requests share 4 slots, and each must match the same prompt run alone with no cache.

## Limits

- 256 tokens of context, prompt included.
- Prompts are processed one at a time, so a burst of long prompts delays requests already running.
- No authentication. The server only listens on your own machine.

## Learning from

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), Andrej Karpathy
- [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/), Stanford
- [vLLM paper](https://arxiv.org/abs/2309.06180) and source code
