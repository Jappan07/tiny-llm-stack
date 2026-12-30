"""Continuous batching.

The engine has a fixed number of slots. Each step gives waiting requests any
free slots, then produces one token for every running request together. A
request that finishes frees its slot at once, so short requests never wait for
long ones to end.
"""

import threading
import time
from collections import deque

import torch

from .model import KVCache

PAD = 32  # prompt lengths are rounded up to this, so the GPU sees few shapes


class Request:
    def __init__(self, prompt, max_tokens=64, temperature=0.0, top_k=0, seed=0, on_token=None):
        self.prompt, self.max_tokens = list(prompt), max_tokens
        self.temperature, self.top_k = temperature, top_k
        # Its own random generator: the output does not depend on which other
        # requests happen to share the batch.
        self.gen = torch.Generator().manual_seed(seed)
        self.on_token = on_token
        self.output, self.error = [], None
        self.cancelled = False
        self.done = threading.Event()
        self.submitted = self.first_token = self.finished = None

    def sample(self, logits):
        if self.temperature <= 0:
            return int(logits.argmax())
        logits = logits / self.temperature
        if 0 < self.top_k < len(logits):
            logits = logits.masked_fill(logits < logits.topk(self.top_k).values[-1], float("-inf"))
        return int(torch.multinomial(logits.softmax(-1), 1, generator=self.gen))


class Engine:
    def __init__(self, model, eot, slots=16):
        self.model, self.eot, self.max_len = model, eot, model.cfg.max_len
        weight = model.embed.weight
        self.device = weight.device
        self.cache = KVCache(model.cfg, slots, self.device, weight.dtype)
        self.active = [None] * slots
        self.waiting = deque()
        self.lock = threading.Condition()
        self.stopping = False

    def submit(self, request):
        if not request.prompt:
            raise ValueError("prompt is empty")
        if request.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if len(request.prompt) + request.max_tokens > self.max_len:
            raise ValueError(f"prompt ({len(request.prompt)} tokens) plus max_tokens "
                             f"({request.max_tokens}) is over the limit of {self.max_len}")
        request.submitted = time.perf_counter()
        with self.lock:
            if self.stopping:
                raise RuntimeError("engine is stopped")
            self.waiting.append(request)
            self.lock.notify()
        return request

    def _finish(self, slot):
        request, self.active[slot] = self.active[slot], None
        request.finished = time.perf_counter()
        request.done.set()

    def _accept(self, slot, logits):
        request = self.active[slot]
        if not request.cancelled:
            token = request.sample(logits)
            if request.first_token is None:
                request.first_token = time.perf_counter()
            if token != self.eot:
                request.output.append(token)
                if request.on_token:
                    request.on_token(token)
                if len(request.output) < request.max_tokens:
                    return
        self._finish(slot)

    def _tensor(self, values):
        return torch.tensor(values, device=self.device)

    def _prefill(self, slot):
        """Run a whole prompt through the model and fill the slot's cache."""
        prompt = self.active[slot].prompt
        length = min(self.max_len, -(-len(prompt) // PAD) * PAD)
        # Padding writes junk past the end of the prompt. It is never read: a
        # token only looks at positions up to its own, and real tokens
        # overwrite the junk before reaching it.
        tokens = self._tensor([prompt + [0] * (length - len(prompt))])
        pos = torch.arange(length, device=self.device)[None]
        logits = self.model(tokens, self.cache, self._tensor([slot]), pos, length,
                            last=self._tensor([len(prompt) - 1]))
        self._accept(slot, logits[0].float().cpu())

    def _decode(self):
        """One new token for every running request, in a single model call."""
        slots = [s for s, r in enumerate(self.active) if r]
        if not slots:
            return
        running = [self.active[s] for s in slots]
        pos = [len(r.prompt) + len(r.output) - 1 for r in running]
        length = min(self.max_len, (max(pos) // PAD + 1) * PAD)
        logits = self.model(self._tensor([[r.output[-1]] for r in running]), self.cache,
                            self._tensor(slots), self._tensor([[p] for p in pos]), length)
        for slot, row in zip(slots, logits[:, 0].float().cpu()):
            self._accept(slot, row)

    @torch.inference_mode()
    def step(self):
        """Do one round of work. Returns False when there is nothing to do."""
        for slot, request in enumerate(self.active):
            while self.active[slot] is None:
                with self.lock:
                    if not self.waiting:
                        break
                    self.active[slot] = self.waiting.popleft()
                self._prefill(slot)
        self._decode()
        return any(self.active) or bool(self.waiting)

    def run_until_done(self):
        while self.step():
            pass

    def _fail_all(self, error):
        with self.lock:
            requests = [r for r in self.active if r] + list(self.waiting)
            self.active = [None] * len(self.active)
            self.waiting.clear()
        for r in requests:
            r.error = error
            r.done.set()

    def serve_forever(self):
        """Loop for a background thread. Sleeps while there is no work."""
        while True:
            with self.lock:
                while not (self.stopping or self.waiting or any(self.active)):
                    self.lock.wait()
                if self.stopping:
                    break
            try:
                self.step()
            except Exception as e:  # one bad step must not hang every client
                self._fail_all(f"{type(e).__name__}: {e}")
        self._fail_all("engine is stopped")

    def stop(self):
        with self.lock:
            self.stopping = True
            self.lock.notify()
