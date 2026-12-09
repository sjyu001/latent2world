"""The latent world-action judge (latent2world.model.Judge) as an HTTP service for the online agent.

    POST /score  {"image_b64", "goal", "candidates", "history"}  ->  {"index", "scores"}
    GET  any path                                                 ->  "ok"

Env: JUDGE_ADAPTER (adapter directory; "none" = unadapted base model), JUDGE_BASE, JUDGE_PORT (9900),
JUDGE_MAXC (candidates scored, 3; set it to K).
"""
import base64
import io
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repository root

ADAPTER = os.environ.get("JUDGE_ADAPTER", "checkpoints/latent2world")
PORT = int(os.environ.get("JUDGE_PORT", "9900"))
MAXC = int(os.environ.get("JUDGE_MAXC", "3"))
MAX_CAND_CHARS = 120        # as in judge training


def make_handler(judge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            try:
                img = Image.open(io.BytesIO(base64.b64decode(req["image_b64"]))).convert("RGB")
                logits = judge.scores(img, req.get("goal", ""), req.get("candidates", []),
                                      req.get("history", []), max_cand_chars=MAX_CAND_CHARS)
                body = json.dumps({"index": int(logits.argmax()),
                                   "scores": [round(float(x), 4) for x in logits.softmax(-1)]}).encode()
            except Exception as ex:
                body = json.dumps({"index": 0, "error": f"{type(ex).__name__}"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    from latent2world.model import BASE_MODEL, Judge
    adapter = None if ADAPTER.lower() in ("", "none", "base") else ADAPTER
    judge = Judge(adapter=adapter, base=os.environ.get("JUDGE_BASE", BASE_MODEL), max_candidates=MAXC)
    print(f"judge ready: {ADAPTER} on :{PORT} (maxc {MAXC})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(judge)).serve_forever()


if __name__ == "__main__":
    main()
