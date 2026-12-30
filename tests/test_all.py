import json
import random
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch

from tiny_llm.engine import Engine, Request
from tiny_llm.model import GPT, Config, KVCache
from tiny_llm.quant import quantize, weight_bytes
from tiny_llm.server import start
from tiny_llm.tokenizer import Tokenizer
from tiny_llm.train import loss_of

TEXT = "def add(a, b):\n    return a + b\n\n\nclass Thing:\n    pass\n" * 20


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.train([TEXT], 300)


@pytest.fixture()
def model(tok):
    torch.manual_seed(0)
    # Large random weights make the outputs clearly different from each other.
    m = GPT(Config(tok.vocab_size, max_len=96, layers=2, heads=4, dim=32, dropout=0.0)).eval()
    for p in m.parameters():
        if p.dim() == 2:
            torch.nn.init.normal_(p, std=0.3)
    return m


def greedy_without_cache(model, eot, prompt, n):
    ids = list(prompt)
    with torch.inference_mode():
        for _ in range(n):
            token = int(model(torch.tensor([ids]))[0, -1].argmax())
            if token == eot:
                break
            ids.append(token)
    return ids[len(prompt):]


@pytest.mark.parametrize("text", [TEXT, "", " ", "\t\r\n  x", "naïve 日本語 🙂\n\n  ok", "a_b1234+=9"])
def test_tokenizer_round_trip(tok, text):
    assert tok.decode(tok.encode(text)) == text
    assert Tokenizer.from_json(tok.to_json()).encode(text) == tok.encode(text)


def test_tokenizer_compresses_and_is_repeatable(tok):
    assert len(tok.encode(TEXT)) < len(TEXT) / 2
    assert Tokenizer.train([TEXT], 300).merges == tok.merges


def test_model_cannot_see_the_future(model):
    a = torch.randint(0, 250, (1, 20))
    b = a.clone()
    b[0, 10:] = torch.randint(0, 250, (10,))
    la, lb = model(a), model(b)
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)
    assert not torch.allclose(la[:, 10:], lb[:, 10:], atol=1e-2)


def test_cache_gives_the_same_logits(model):
    ids = torch.randint(0, 250, (1, 30))
    full = model(ids)
    cache = KVCache(model.cfg, 3, "cpu", torch.float32)
    slot = torch.tensor([2])
    out = [model(ids[:, :12], cache, slot, torch.arange(12)[None], 12)]
    for i in range(12, 30):
        out.append(model(ids[:, i:i + 1], cache, slot, torch.tensor([[i]]), 32))
    assert torch.allclose(torch.cat(out, 1), full, atol=1e-4)


def test_batching_does_not_change_any_output(model, tok):
    rng = random.Random(1)
    # More requests than slots, so slots are reused while others still run.
    jobs = [([rng.randrange(250) for _ in range(rng.randint(1, 45))], rng.randint(1, 40))
            for _ in range(17)]
    engine = Engine(model, tok.eot, slots=4)
    requests = [engine.submit(Request(p, n)) for p, n in jobs]
    engine.run_until_done()
    for request, (prompt, n) in zip(requests, jobs):
        assert request.done.is_set() and request.error is None
        assert request.output == greedy_without_cache(model, tok.eot, prompt, n)


def test_sampling_depends_on_the_seed_not_on_the_batch(model, tok):
    def run(slots, extra):
        engine = Engine(model, tok.eot, slots)
        r = engine.submit(Request([1, 2, 3], 20, temperature=1.0, top_k=50, seed=7))
        for i in range(extra):
            engine.submit(Request([i + 4], 15, temperature=1.0, seed=i))
        engine.run_until_done()
        return r.output
    assert run(1, 0) == run(4, 6)


def test_end_of_text_stops_and_is_not_returned(model, tok):
    with torch.no_grad():
        expected = greedy_without_cache(model, -1, [5, 6], 10)
    stop = expected[4]
    engine = Engine(model, stop, slots=1)
    r = engine.submit(Request([5, 6], 10))
    engine.run_until_done()
    assert r.output == expected[:expected.index(stop)]


def test_engine_rejects_what_cannot_fit(model, tok):
    engine = Engine(model, tok.eot, slots=1)
    for prompt, n in [([], 5), ([1] * 90, 7), ([1], 0)]:
        with pytest.raises(ValueError):
            engine.submit(Request(prompt, n))
    r = engine.submit(Request([1] * 90, 6))  # exactly full
    engine.run_until_done()
    assert r.output == greedy_without_cache(model, tok.eot, [1] * 90, 6)


def test_int8_is_smaller_and_close(model):
    ids = torch.randint(0, 250, (2, 20))
    before, size = model(ids), weight_bytes(model)
    after = quantize(model)(ids)
    assert weight_bytes(model) < size
    assert (before - after).abs().mean() < 0.05 * before.abs().mean()


def test_model_can_learn(tok):
    torch.manual_seed(0)
    m = GPT(Config(tok.vocab_size, max_len=32, layers=2, heads=4, dim=64, dropout=0.0))
    ids = torch.tensor(tok.encode(TEXT)[:132]).view(4, 33)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = loss_of(m, ids[:, :-1], ids[:, 1:]).item()
    for _ in range(80):
        loss = loss_of(m, ids[:, :-1], ids[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first


@pytest.fixture()
def url(model, tok):
    engine = Engine(model, tok.eot, slots=2)
    server = start(engine, tok, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    engine.stop()


def post(url, data):
    body = data if isinstance(data, bytes) else json.dumps(data).encode()
    return urllib.request.urlopen(urllib.request.Request(url + "/generate", body), timeout=30).read()


def test_server_stream_matches_plain_reply_under_load(url):
    results = {}

    def call(i):
        job = {"prompt": f"def f{i}(", "max_tokens": 12, "seed": i}
        plain = json.loads(post(url, job))
        lines = [json.loads(x) for x in post(url, {**job, "stream": True}).splitlines()]
        results[i] = (plain, "".join(x.get("text", "") for x in lines), lines[-1])

    threads = [threading.Thread(target=call, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join(30) for t in threads]
    assert len(results) == 6
    for plain, streamed, last in results.values():
        assert streamed == plain["text"]
        assert last == {"done": True, "tokens": plain["tokens"]}


@pytest.mark.parametrize("bad", [b"{", b"[]", {}, {"prompt": 5}, {"prompt": ""},
                                 {"prompt": "x", "max_tokens": 9999},
                                 {"prompt": "x", "temperature": "hot"},
                                 {"prompt": "x", "top_k": True}])
def test_server_rejects_bad_requests(url, bad):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url, bad)
    assert e.value.code == 400


def test_failed_step_reaches_the_client(model, tok, monkeypatch):
    engine = Engine(model, tok.eot, slots=1)
    monkeypatch.setattr(engine, "_decode", lambda: 1 / 0)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    r = engine.submit(Request([1, 2], 5))
    assert r.done.wait(10) and "ZeroDivisionError" in r.error
    engine.stop()


def test_client_that_leaves_frees_its_slot(model, monkeypatch):
    tok = Tokenizer.train([TEXT], 300)
    engine = Engine(model, eot=-1, slots=1)
    decode = engine._decode
    monkeypatch.setattr(engine, "_decode", lambda: (time.sleep(0.05), decode()))
    server = start(engine, tok, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    body = json.dumps({"prompt": "x", "max_tokens": 90, "stream": True}).encode()
    with socket.create_connection(("127.0.0.1", server.server_port)) as s:
        s.sendall(b"POST /generate HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        assert s.recv(1000)
        request = engine.active[0]
    # Producing all 90 tokens would take over 4 seconds.
    assert request.done.wait(2) and request.cancelled and len(request.output) < 60
    server.shutdown()
    server.server_close()
    engine.stop()
