#!/usr/bin/env python3
"""Serve an Emscripten/WebGPU build with the isolation headers pthreads need."""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import pathlib
import ssl


class WebGpuHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".wgsl": "text/wgsl; charset=utf-8",
        ".json": "application/json",
        ".glb": "model/gltf-binary",
    }

    def guess_type(self, path: str) -> str:
        if getattr(self, "_gzip_response", False) and path.endswith(".gz"):
            path = path[:-3]
        return super().guess_type(path)

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        if getattr(self, "_gzip_response", False):
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        super().end_headers()

    def send_head(self):
        # Prefer build-time precompressed artifacts without changing their URL.
        path = pathlib.Path(self.translate_path(self.path))
        accepts_gzip = "gzip" in self.headers.get("Accept-Encoding", "")
        compressed = path.with_name(path.name + ".gz")
        if accepts_gzip and path.is_file() and compressed.is_file():
            original = self.translate_path
            self.translate_path = lambda _url: os.fspath(compressed)
            self._gzip_response = True
            try:
                response = super().send_head()
            finally:
                self.translate_path = original
                self._gzip_response = False
            return response
        return super().send_head()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="build/wasm-webgpu/bin")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cert", help="PEM certificate (enables HTTPS)")
    parser.add_argument("--key", help="PEM private key")
    args = parser.parse_args()

    root = pathlib.Path(args.root).resolve()
    handler = functools.partial(WebGpuHandler, directory=os.fspath(root))
    server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    scheme = "http"
    if args.cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(args.cert, args.key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print(f"Serving {root} at {scheme}://{args.host}:{args.port}")
    print("COOP=same-origin, COEP=require-corp, CORP=same-origin")
    server.serve_forever()


if __name__ == "__main__":
    main()
