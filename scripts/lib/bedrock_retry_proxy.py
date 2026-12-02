#!/usr/bin/env python3
"""Localhost transparent HTTP retry proxy for Amazon Bedrock OpenAI Responses API.

Codex CLI 0.169.0 aborts immediately (~0.3s) on Bedrock HTTP 429 responses even
with high request_max_retries. This stdlib-only proxy sits on 127.0.0.1:<port>,
forwards requests to Bedrock, retries HTTP 429/5xx and transient socket errors
with exponential backoff before returning headers to Codex, and streams SSE
responses chunk-by-chunk with zero buffering.
"""
from __future__ import annotations

import argparse
import http.client
import http.server
import random
import signal
import socketserver
import ssl
import sys
import time
import urllib.parse

RETRY_STATUSES = {429, 500, 502, 503, 504, 529}
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}
BACKOFF_STEPS = (3.0, 6.0, 12.0, 20.0, 30.0, 45.0, 60.0)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    sys.stderr.write(f"[bedrock-retry-proxy {ts}] {msg}\n")
    sys.stderr.flush()


def _parse_retry_after(val: str | None) -> float | None:
    if not val:
        return None
    try:
        sec = float(val.strip())
        if 0.0 <= sec <= 300.0:
            return sec
    except ValueError:
        pass
    return None


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(
    upstream_scheme: str,
    upstream_host: str,
    upstream_port: int,
    upstream_prefix: str,
    max_retries: int,
    timeout_s: float,
):
    ssl_ctx = ssl.create_default_context() if upstream_scheme == "https" else None

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            # Keep logs quiet on normal 200s; retries and errors log via _log.
            return

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                while True:
                    size_line = self.rfile.readline()
                    if not size_line:
                        break
                    size_str = size_line.split(b";", 1)[0].strip()
                    if not size_str:
                        continue
                    n = int(size_str, 16)
                    if n == 0:
                        # Consume trailing CRLF / headers until blank line.
                        while True:
                            trailer = self.rfile.readline()
                            if not trailer or trailer in (b"\r\n", b"\n"):
                                break
                        break
                    chunks.append(self.rfile.read(n))
                    self.rfile.read(2)  # trailing CRLF
                return b"".join(chunks)
            cl = self.headers.get("Content-Length")
            if cl is not None:
                return self.rfile.read(int(cl))
            return b""

        def _forward_headers(self) -> dict[str, str]:
            out: dict[str, str] = {}
            for k, v in self.headers.items():
                if k.lower() in HOP_BY_HOP:
                    continue
                out[k] = v
            out["Host"] = (
                f"{upstream_host}:{upstream_port}"
                if (upstream_scheme == "http" and upstream_port != 80)
                or (upstream_scheme == "https" and upstream_port != 443)
                else upstream_host
            )
            out["Connection"] = "close"
            return out

        def _open_conn(self) -> http.client.HTTPConnection:
            if upstream_scheme == "https":
                return http.client.HTTPSConnection(
                    upstream_host,
                    upstream_port,
                    timeout=timeout_s,
                    context=ssl_ctx,
                )
            return http.client.HTTPConnection(
                upstream_host,
                upstream_port,
                timeout=timeout_s,
            )

        def _handle(self) -> None:
            body = self._read_request_body()
            headers = self._forward_headers()
            headers["Content-Length"] = str(len(body))
            req_path = self.path
            if upstream_prefix and not req_path.startswith(upstream_prefix):
                req_path = upstream_prefix.rstrip("/") + "/" + req_path.lstrip("/")

            conn: http.client.HTTPConnection | None = None
            resp: http.client.HTTPResponse | None = None

            for attempt in range(max_retries + 1):
                try:
                    conn = self._open_conn()
                    conn.request(self.command, req_path, body=body, headers=headers)
                    resp = conn.getresponse()
                except Exception as exc:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        conn = None
                    if attempt >= max_retries:
                        msg = f"upstream error after {attempt + 1} attempts: {exc}\n".encode()
                        self.send_response(502)
                        self.send_header("Content-Type", "text/plain")
                        self.send_header("Content-Length", str(len(msg)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(msg)
                        self.wfile.flush()
                        return
                    base = BACKOFF_STEPS[min(attempt, len(BACKOFF_STEPS) - 1)]
                    delay = base * random.uniform(0.8, 1.2)
                    _log(
                        f"attempt {attempt + 1}/{max_retries + 1} err={type(exc).__name__}: {exc}; "
                        f"sleeping {delay:.1f}s"
                    )
                    time.sleep(delay)
                    continue

                if resp.status in RETRY_STATUSES and attempt < max_retries:
                    status_code = resp.status
                    req_id = resp.getheader("x-amzn-requestid") or resp.getheader("x-request-id") or ""
                    ra = _parse_retry_after(resp.getheader("Retry-After"))
                    try:
                        err_preview = resp.read(256).decode("utf-8", errors="replace").strip()
                    except Exception:
                        err_preview = ""
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                    resp = None
                    base = BACKOFF_STEPS[min(attempt, len(BACKOFF_STEPS) - 1)]
                    delay = ra if ra is not None else base * random.uniform(0.85, 1.25)
                    _log(
                        f"attempt {attempt + 1}/{max_retries + 1} status={status_code} "
                        f"req_id={req_id} sleeping {delay:.1f}s body={err_preview[:120]!r}"
                    )
                    time.sleep(delay)
                    continue
                break

            assert conn is not None and resp is not None
            try:
                resp_headers = [
                    (k, v)
                    for k, v in resp.getheaders()
                    if k.lower() not in HOP_BY_HOP
                ]
                content_length = resp.getheader("Content-Length")
                is_stream = content_length is None or "text/event-stream" in (
                    resp.getheader("Content-Type") or ""
                ).lower()

                self.send_response(resp.status, resp.reason)
                for k, v in resp_headers:
                    self.send_header(k, v)
                if is_stream:
                    self.send_header("Transfer-Encoding", "chunked")
                else:
                    self.send_header("Content-Length", content_length)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                if is_stream:
                    while True:
                        chunk = resp.read1(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        do_GET = _handle
        do_POST = _handle
        do_PUT = _handle
        do_DELETE = _handle
        do_PATCH = _handle
        do_OPTIONS = _handle

    return ProxyHandler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument(
        "--upstream",
        default="https://bedrock-runtime.us-west-2.amazonaws.com",
        help="Upstream origin (e.g. https://bedrock-runtime.us-west-2.amazonaws.com)",
    )
    ap.add_argument("--max-retries", type=int, default=60)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    parsed = urllib.parse.urlparse(args.upstream)
    scheme = parsed.scheme or "https"
    host = parsed.hostname or ""
    if not host:
        raise SystemExit(f"invalid upstream URL: {args.upstream}")
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path or ""

    handler = _make_handler(scheme, host, port, prefix, args.max_retries, args.timeout)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    bound_host, bound_port = server.server_address
    sys.stdout.write(f"http://{bound_host}:{bound_port}\n")
    sys.stdout.flush()

    def _stop(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
