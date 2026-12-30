"""HTTP server: python -m tiny_llm.server

POST /generate  {"prompt": "...", "max_tokens": 64, "temperature": 0.8,
                 "top_k": 40, "seed": 0, "stream": false}
GET  /health
"""

import argparse
import codecs
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import checkpoint
from .engine import Engine, Request
from .quant import quantize

MAX_BODY = 1_000_000


def number(body, name, default, kind, low, high):
    value = body.get(name, default)
    allowed = (int, float) if kind is float else int
    if isinstance(value, bool) or not isinstance(value, allowed) or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}")
    return kind(value)


def make_handler(engine, tokenizer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != "/health":
                return self.reply(404, {"error": "not found"})
            self.reply(200, {"status": "ok", "slots": len(engine.active),
                             "running": sum(r is not None for r in engine.active),
                             "waiting": len(engine.waiting)})

        def do_POST(self):
            if self.path != "/generate":
                return self.reply(404, {"error": "not found"})
            tokens = queue.Queue()
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_BODY:
                    raise ValueError(f"body must be 1 to {MAX_BODY} bytes")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or not isinstance(body.get("prompt"), str):
                    raise ValueError("prompt must be a string")
                stream = body.get("stream", False) is True
                request = Request(
                    tokenizer.encode(body["prompt"]),
                    number(body, "max_tokens", 64, int, 1, engine.max_len),
                    number(body, "temperature", 0.8, float, 0, 10),
                    number(body, "top_k", 40, int, 0, tokenizer.vocab_size),
                    number(body, "seed", 0, int, 0, 2**63 - 1),
                    on_token=tokens.put if stream else None)
                engine.submit(request)
            except ValueError as e:  # includes malformed JSON
                return self.reply(400, {"error": str(e)})
            except RuntimeError as e:
                return self.reply(503, {"error": str(e)})
            if stream:
                return self.stream(request, tokens)
            request.done.wait()
            if request.error:
                return self.reply(500, {"error": request.error})
            self.reply(200, {"text": tokenizer.decode(request.output),
                             "tokens": len(request.output)})

        def stream(self, request, tokens):
            """One JSON object per line, as tokens arrive."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            # A character can span two tokens, so decode bytes incrementally.
            decoder = codecs.getincrementaldecoder("utf-8")("replace")

            def send(data):
                self.wfile.write(json.dumps(data).encode() + b"\n")
                self.wfile.flush()

            try:
                while not (request.done.is_set() and tokens.empty()):
                    try:
                        token = tokens.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    text = decoder.decode(tokenizer.decode_bytes([token]))
                    if text:
                        send({"text": text})
                rest = decoder.decode(b"", final=True)
                if rest:
                    send({"text": rest})
                send({"error": request.error} if request.error
                     else {"done": True, "tokens": len(request.output)})
            except (BrokenPipeError, ConnectionResetError):
                request.cancelled = True  # client left: free the slot

    return Handler


def start(engine, tokenizer, host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), make_handler(engine, tokenizer))
    server.daemon_threads = True
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/model.pt"))
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--device")
    args = ap.parse_args()
    model, tok = checkpoint.load(args.checkpoint, checkpoint.pick_device(args.device))
    if args.int8:
        quantize(model)
    engine = Engine(model, tok.eot, args.slots)
    server = start(engine, tok, port=args.port)
    print(f"http://127.0.0.1:{args.port}  ({args.slots} slots)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        engine.stop()


if __name__ == "__main__":
    main()
