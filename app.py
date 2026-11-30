"""Local dashboard serving executed scientific results, with explicit missing-data status."""

import functools
import http.server
import json
from pathlib import Path
import socketserver

ROOT = Path(__file__).resolve().parent
PORT = 8501


def load_results():
    path = ROOT / "outputs/corrected/dashboard.json"
    if not path.exists():
        return {
            "status": "pending",
            "message": "Corrected experiments are not complete. No results are substituted.",
        }
    return {"status": "complete", **json.loads(path.read_text())}


class DashboardHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ["/api/results", "/api/summary"]:
            data = load_results()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(json.dumps(data, allow_nan=False).encode())
            return
        return super().do_GET()


def start_server():
    handler = functools.partial(DashboardHandler, directory=str(ROOT))
    with socketserver.TCPServer(("127.0.0.1", PORT), handler) as server:
        print(f"Dashboard: http://localhost:{PORT}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    start_server()
