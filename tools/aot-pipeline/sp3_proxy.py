#!/usr/bin/env python3
"""Local caching proxy for browserbench.org/Speedometer3.0 that captures full Sync/Async JSON.

Usage:
    sp3_proxy.py [port] [report_path] [cache_dir]
"""
import hashlib
import http.server
import os
import socketserver
import sys
import urllib.error
import urllib.request

UPSTREAM = "https://browserbench.org/Speedometer3.0"
CACHE_DIR = os.path.expanduser(os.environ.get("SP3_CACHE_DIR", "~/.sp3_cache"))
REPORT_PATH = os.environ.get("SP3_REPORT_PATH", "/tmp/sp3_report.json")

HOOK_TARGET = 'this._showSection("#summary");'
HOOK_REPLACE = (
    'this._showSection("#summary");'
    'try{fetch("/__sp3_report",{method:"POST",body:this._formattedJSONResult({modern:true})});}catch(e){}'
)


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        if self.path == "/__sp3_report":
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n)
            with open(REPORT_PATH, "wb") as f:
                f.write(body)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"OK")
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]
        if not path_only or path_only == "/":
            path_only = "/"
        key = hashlib.sha256(path_only.encode()).hexdigest()
        cfile = os.path.join(CACHE_DIR, key)
        mfile = cfile + ".meta"
        if os.path.exists(cfile) and os.path.exists(mfile):
            with open(cfile, "rb") as f:
                data = f.read()
            with open(mfile, "r") as f:
                parts = f.read().splitlines()
                status = int(parts[0])
                ctype = parts[1] if len(parts) > 1 else "application/octet-stream"
        else:
            url = UPSTREAM + path_only
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    status = resp.status
                    data = resp.read()
                    ctype = resp.headers.get("Content-Type", "application/octet-stream")
            except urllib.error.HTTPError as e:
                status = e.code
                data = e.read()
                ctype = e.headers.get("Content-Type", "text/plain")
            except Exception as e:
                sys.stderr.write(f"ERR {path_only}: {e}\n")
                self.send_response(502)
                self.end_headers()
                self.wfile.write(str(e).encode())
                return
            with open(cfile, "wb") as f:
                f.write(data)
            with open(mfile, "w") as f:
                f.write(f"{status}\n{ctype}\n")

        if status == 200 and path_only.endswith("/resources/main.mjs"):
            text = data.decode("utf-8")
            if HOOK_TARGET in text:
                text = text.replace(HOOK_TARGET, HOOK_REPLACE, 1)
                data = text.encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


class ReusableTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    if len(sys.argv) > 2:
        REPORT_PATH = sys.argv[2]
    if len(sys.argv) > 3:
        CACHE_DIR = os.path.expanduser(sys.argv[3])
    os.makedirs(CACHE_DIR, exist_ok=True)
    with ReusableTCPServer(("127.0.0.1", port), ProxyHandler) as httpd:
        httpd.serve_forever()
