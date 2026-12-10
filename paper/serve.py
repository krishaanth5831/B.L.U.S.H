#!/usr/bin/env python3
"""Live-reload server for the paper. Standard library only.

    python3 paper/serve.py [port]     # default 8765, then open http://127.0.0.1:8765/

Serves this folder and reloads the open page whenever a file in it changes. The reload
snippet is added on the way out, so index.html itself stays clean for publishing.
"""
import http.server
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
WATCHED = (".html", ".css", ".js", ".svg", ".png", ".jpg", ".jpeg", ".webp")

SNIPPET = (
    b"<script>(function(){var last=null;function tick(){fetch('/__stamp',{cache:'no-store'})"
    b".then(function(r){return r.text()}).then(function(t){if(last!==null&&t!==last){location.reload();return}"
    b"last=t;setTimeout(tick,700)}).catch(function(){setTimeout(tick,1500)})}tick()})();</script>"
)


def stamp() -> str:
    """Newest modification time of any watched file, as text."""
    newest = 0
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in files:
            if name.endswith(WATCHED):
                try:
                    newest = max(newest, os.stat(os.path.join(dirpath, name)).st_mtime_ns)
                except OSError:
                    pass
    return str(newest)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/__stamp":
            return self._send(stamp().encode(), "text/plain")
        path = self.translate_path(route)
        if os.path.isdir(path):
            path = os.path.join(path, "index.html")
        if path.endswith(".html") and os.path.isfile(path):
            with open(path, "rb") as fh:
                data = fh.read()
            data = data.replace(b"</body>", SNIPPET + b"</body>") if b"</body>" in data else data + SNIPPET
            return self._send(data, "text/html; charset=utf-8")
        return super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):  # quiet
        pass


if __name__ == "__main__":
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"paper: http://127.0.0.1:{PORT}/  (serving {ROOT})", flush=True)
        httpd.serve_forever()
