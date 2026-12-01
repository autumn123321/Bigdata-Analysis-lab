"""Validate the iteration-three snapshot and serve the workbench on loopback."""
import errno
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import graph_api
from server import Handler


def main():
    result = graph_api.invoke("build_graph", {})
    if result["state"] != "ready":
        raise SystemExit("图谱未就绪：" + result["reason"])
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1",8766),Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE and getattr(error,"winerror",None) != 10048:
            raise
        httpd = ThreadingHTTPServer(("127.0.0.1",0),Handler)
    with httpd:
        print("图谱校验通过",result["graph_version"],flush=True)
        print(f"演示网址 http://127.0.0.1:{httpd.server_port}  （Ctrl+C 停止）",flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
