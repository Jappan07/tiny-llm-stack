# tiny-llm-stack

A small language model stack, written from scratch to understand each layer: the model, the server that runs it, and the training that improves it.

**Status: just set up. No code yet; stage 1 is next.**

| Stage | Goal | Done when | Status |
|---|---|---|---|
| 1. Tiny GPT | Tokeniser, attention and training loop in PyTorch | It trains and generates text, and I can explain every line | Next |
| 2. Model server | KV cache, continuous batching, quantisation | Within 3x of vLLM's throughput on one GPU | Not started |
| 3. Coding model | Fine-tune a small open model, then reinforcement learning with passing tests as the reward | Beats the original on tasks it never saw | Not started |
| 4. Many machines | Queues, scheduling, failure recovery | A machine dies under load and no request is lost | Not started |

## Rules

- The core code is written by hand. AI may explain and review it, not write it.
- Speed, cost and accuracy are measured before and after each change.
- Each stage ends with a write-up, including what failed.

## Results

None yet. Benchmarks will go here with the hardware, settings and commands needed to repeat them.

## Learning from

- [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), Andrej Karpathy
- [CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/), Stanford
- [vLLM paper](https://arxiv.org/abs/2309.06180) and source code
