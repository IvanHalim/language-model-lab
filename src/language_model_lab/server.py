"""Small loopback-only playground; no web framework or hosted service required."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
import json
import math
import torch
from .checkpoint import load_checkpoint
from .models import MiniGPT
from .sampling import generate, next_logits, sampling_probabilities, context_tensor
from .tokenizers import BOS, UNK


class Playground:
    def __init__(self, checkpoint):
        torch.set_num_threads(1)
        self.model, self.tokenizer, self.metadata = load_checkpoint(checkpoint)

    def meta(self):
        return {
            "model": self.model.config.kind,
            "tokenizer": self.tokenizer.to_dict()["kind"],
            "vocab_size": self.tokenizer.vocab_size,
            "context_length": self.model.config.context_length,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "metadata": self.metadata,
        }

    def handle(self, route, payload):
        if not isinstance(payload, dict):
            raise ValueError("Request must be a JSON object")
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str) or len(prompt) > 2000:
            raise ValueError("Prompt must be a string of at most 2,000 characters")
        ids = self.tokenizer.encode(prompt)
        width = self.model.config.context_length
        active = min(width, 1 + len(ids))
        cropped = 1 + len(ids) - active  # count in [BOS] + prompt
        if route == "/api/tokenize":
            return {
                "ids": ids,
                "labels": [self.tokenizer.label(i) for i in ids],
                "active_context": active,
                "cropped": cropped,
                "bos_visible": cropped == 0,
                "context_limit": width,
                "first_position": 0 if isinstance(self.model, MiniGPT) else width - active,
                "position_kind": "learned positions" if isinstance(self.model, MiniGPT) else "MLP input slots",
                "characters": len(prompt),
                "bytes": len(prompt.encode()),
                "tokens": len(ids),
                "unknowns": ids.count(UNK),
            }
        if route == "/api/attention":
            if not isinstance(self.model, MiniGPT):
                return {"available": False, "reason": "Attention is available for GPT checkpoints only."}
            context = ([BOS] + ids)[-self.model.config.context_length :]
            with torch.no_grad():
                _, attention = self.model.sequence_logits(context_tensor(context, len(context)), True)
            return {
                "available": True,
                "labels": [self.tokenizer.label(i) for i in context],
                "positions": list(range(len(context))),
                "weights": attention[-1][0].tolist(),
                "layer": self.model.config.num_layers,
            }
        if route not in {"/api/predict", "/api/generate"}:
            raise ValueError("Unknown API route")
        temperature = float(payload.get("temperature", 0.8))
        top_p = float(payload.get("top_p", 1.0))
        top_k = payload.get("top_k", 0)
        seed, tokens = payload.get("seed", 42), payload.get("tokens", 120)
        if not math.isfinite(temperature) or not 0 <= temperature <= 3:
            raise ValueError("Temperature must be between 0 and 3")
        if not isinstance(top_k, int) or not 0 <= top_k <= self.tokenizer.vocab_size:
            raise ValueError("top_k must be an integer within the vocabulary size")
        if not 0 < top_p <= 1 or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("Use top_p in (0,1] and an integer seed in [0, 2^32)")
        if not isinstance(tokens, int) or not 1 <= tokens <= 400:
            raise ValueError("Generate between 1 and 400 tokens")
        if route == "/api/generate":
            return generate(self.model, self.tokenizer, prompt, tokens, temperature, top_k, top_p, seed)
        logits = next_logits(self.model, self.tokenizer, prompt)
        raw = torch.softmax(logits.double(), dim=-1)
        sampled = sampling_probabilities(logits, temperature, top_k, top_p)
        indices = raw.argsort(descending=True)[:12].tolist()
        return {
            "predictions": [
                {
                    "id": i,
                    "label": self.tokenizer.label(i),
                    "raw": raw[i].item(),
                    "sampled": sampled[i].item(),
                }
                for i in indices
            ],
            "unknowns": ids.count(UNK),
            "visible_mass": raw[indices].sum().item(),
        }


def create_server(checkpoint, port=8765):
    app = Playground(checkpoint)
    html = files("language_model_lab").joinpath("assets/playground.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status, content, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def json_response(self, status, payload):
            self.send_content(status, json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())

        def do_GET(self):
            if self.path == "/":
                self.send_content(200, html, "text/html")
            elif self.path == "/api/meta":
                self.json_response(200, app.meta())
            else:
                self.json_response(404, {"error": "Not found"})

        def do_POST(self):
            # Do not accept cross-origin browser writes or cross-site form submissions.
            origin = self.headers.get("Origin")
            expected = f"http://127.0.0.1:{self.server.server_port}"
            if origin and origin != expected:
                self.json_response(403, {"error": "Use the loopback playground origin"})
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                self.json_response(415, {"error": "Use application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 16384:
                    raise ValueError("Request size must be between 1 and 16,384 bytes")
                payload = json.loads(self.rfile.read(length))
                self.json_response(200, app.handle(self.path, payload))
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                self.json_response(400, {"error": str(error)})

        def log_message(self, format, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(checkpoint, port=8765):
    server = create_server(checkpoint, port)
    print(f"Language Model Lab: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
