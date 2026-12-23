"""Build and serve the documentation from any working directory."""
import argparse
import functools
import http.server
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "_build" / "html"

def build():
    for builder, folder in (("html", "html"), ("doctest", "doctest")):
        subprocess.run(
            [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-b", builder,
             str(ROOT / "docs"), str(ROOT / "docs" / "_build" / folder)],
            cwd=ROOT, check=True,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "serve"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "build" or not (OUTPUT / "index.html").exists():
        build()
    if args.command == "serve":
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(OUTPUT))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
            print(f"BEGE preview at http://127.0.0.1:{args.port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
