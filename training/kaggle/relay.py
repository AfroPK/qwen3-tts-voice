"""Option B for Kaggle: a tiny token-gated file relay on YOUR machine.

    python relay.py <random-token> <dir>        # serves <dir>/bundle.tar.gz, stores uploads in <dir>/kaggle_out/

GET  /<token>/bundle.tar.gz      -> the training bundle
PUT  /<token>/up/<name>          -> saved into <dir>/kaggle_out/<name> (adapters, speaker.safetensors, train.log)
Binds to 127.0.0.1 only; expose it with tunnel.sh (temporary cloudflared quick tunnel) and stop both when the run is
done. Make the token long and random:  python -c "import secrets; print(secrets.token_urlsafe(24))"
"""
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOK, ROOT = sys.argv[1], Path(sys.argv[2])
UP = ROOT / "kaggle_out"
UP.mkdir(parents=True, exist_ok=True)


class H(BaseHTTPRequestHandler):
    def _ok(self, code, body=b"ok"):
        self.send_response(code); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != f"/{TOK}/bundle.tar.gz":
            return self._ok(404, b"no")
        data = (ROOT / "bundle.tar.gz").read_bytes()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)

    def do_PUT(self):
        m = re.fullmatch(rf"/{re.escape(TOK)}/up/([A-Za-z0-9_.\-]+)", self.path)
        if not m:
            return self._ok(404, b"no")
        n = int(self.headers.get("Content-Length", 0))
        (UP / m.group(1)).write_bytes(self.rfile.read(n))
        self._ok(200)

    def log_message(self, f, *args):     # never log the token
        sys.stderr.write("%s %s\n" % (self.command, self.path.replace(TOK, "TOKEN")))


ThreadingHTTPServer(("127.0.0.1", 8899), H).serve_forever()
