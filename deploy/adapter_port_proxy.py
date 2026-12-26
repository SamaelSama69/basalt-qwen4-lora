#!/usr/bin/env python3
"""adapter_port_proxy.py - port-per-adapter serving over ONE engine instance ("something C").

    adapter_port_proxy.py [listen-port] [target-base] [adapter-name]
    defaults: 8991 -> http://127.0.0.1:8990 with lora=qwen4-opencode-b

The engine (basalt serve) runs one base-model instance with ONE selected adapter generation
(Phase 5 batch-LoRA policy).  This proxy gives a second adapter its own port: requests arriving
here carry this port's adapter key; if the engine is on another generation the proxy retries
through the drain-gated switch (the engine refuses a switch while slots decode - the proxy
waits it out), and it lazily registers the adapter when it is not in the registry yet.
Streaming responses pass through chunk-by-chunk.

Trade-off (documented, by design): concurrent use of the two ports time-slices the single
selected generation - every flip costs a drained switch (seconds).  True simultaneous
different-adapter throughput is the per-row-delta feature (item 5 candidate), not this proxy.

Stdlib only.
"""
import json
import re
import sys
import time
import http.client
import http.server
import socketserver
import urllib.parse

LISTEN_PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8991
TARGET = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8990"
ADAPTER = sys.argv[3] if len(sys.argv) > 3 else "qwen4-opencode-b"
TARGET_HOST = urllib.parse.urlsplit(TARGET).hostname
TARGET_PORT = urllib.parse.urlsplit(TARGET).port or 80

RETRYABLE = re.compile(r"generation switch refused|LoRA adapter not loaded|not loaded; register", re.I)
MAX_WAIT_S = 90.0
BACKOFF_S = 2.0


def ensure_registered():
    """Register this port's adapter if the engine does not have it (200 = ok; 409 = busy)."""
    conn = http.client.HTTPConnection(TARGET_HOST, TARGET_PORT, timeout=60)
    try:
        conn.request("POST", "/v1/load_lora_adapter",
                     body=json.dumps({"lora_name": ADAPTER}).encode(),
                     headers={"Content-Type": "application/json"})
        return conn.getresponse().status
    finally:
        conn.close()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet: the launch log carries the story
        pass

    def _handle(self, method):
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else None

        inject = method == "POST" and path.rstrip("/").endswith(("/chat/completions", "/completions"))
        stream_req = False
        if inject and raw:
            try:
                obj = json.loads(raw)
                obj["lora"] = ADAPTER
                stream_req = obj.get("stream") is True
                raw = json.dumps(obj).encode()
            except Exception:
                pass  # not JSON (or empty): forward as-is

        deadline = time.time() + MAX_WAIT_S
        while True:
            conn = http.client.HTTPConnection(TARGET_HOST, TARGET_PORT, timeout=600)
            conn.request(method, path, body=raw, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()

            if stream_req and resp.status == 200:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                conn.close()
                return

            data = resp.read()
            conn.close()
            retry = False
            if inject and resp.status in (400, 409) and RETRYABLE.search(data.decode(errors="replace")):
                ensure_registered()   # register (or nudge the busy switch); then wait it out
                retry = time.time() < deadline
            if retry:
                time.sleep(BACKOFF_S)
                continue

            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in ("transfer-encoding", "connection"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    srv = Server(("0.0.0.0", LISTEN_PORT), Handler)
    print(f"adapter_port_proxy: {LISTEN_PORT} -> {TARGET} lora={ADAPTER}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()