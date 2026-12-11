import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = os.environ.get("ORDIN_MOCK_MODEL", "medsiglip")
HOST = "0.0.0.0"
PORT = int(os.environ.get("ORDIN_MOCK_PORT", "8781"))
MAX_REQUEST_BYTES = 20 * 1024 * 1024
MAX_RESPONSE_BYTES = 48 * 1024 * 1024

def send_json(handler, status, payload):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format_string, *args):
        return
    def do_GET(self):
        if self.path == "/health":
            send_json(self, 200, {"status": "ready", "mock": True, "model": MODEL,
                                  "checkpoint": "not-provisioned", "device": "none",
                                  "device_supported": False})
        elif self.path == "/v1/capabilities":
            send_json(self, 200, {"mock": True, "model": MODEL,
                                  "checkpoint_revision": "not-provisioned",
                                  "tasks": ["image_text_similarity"]})
        else:
            send_json(self, 404, {"error": "Not found"})
    def do_POST(self):
        if not self.path.startswith("/v1/infer/"):
            send_json(self, 404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            send_json(self, 400, {"error": "A valid Content-Length is required"})
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            send_json(self, 413, {"error": "Request size is outside the allowed limit"})
            return
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            send_json(self, 400, {"error": "Invalid JSON request"})
            return
        task = request.get("task", "unknown")
        request_id = request.get("request_id", "invalid")
        scenario = request.get("parameters", {}).get("scenario", "success")
        if scenario == "invalid_input":
            send_json(self, 422, {"error": "Mock invalid input"})
        elif scenario == "unavailable":
            send_json(self, 503, {"error": "Mock worker unavailable"})
        elif scenario == "timeout":
            send_json(self, 504, {"error": "Mock worker timed out"})
        elif scenario == "oversized_response":
            body = b"x" * (MAX_RESPONSE_BYTES + 1)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif scenario == "oversized_request":
            send_json(self, 413, {"error": "Mock request too large"})
        elif scenario == "malformed":
            body = b"{not valid json"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif scenario == "inference_failure":
            send_json(self, 500, {"error": "Mock inference failure"})
        else:
            parameters = request.get("parameters", {})
            texts = parameters.get("texts")
            candidate_ids = parameters.get("candidate_ids")
            if (
                not isinstance(texts, list)
                or not texts
                or not isinstance(candidate_ids, list)
                or len(candidate_ids) != len(texts)
                or any(not isinstance(text, str) for text in texts)
            ):
                send_json(self, 422, {"error": "Mock candidates are invalid"})
                return
            candidates = [
                {
                    "candidate_id": candidate_ids[index],
                    "text": text,
                    "score": (len(texts) - index) / (len(texts) + 1),
                    "rank": index + 1,
                }
                for index, text in enumerate(texts)
            ]
            send_json(self, 200, {"schema_version": "1.0", "request_id": request_id,
                                  "status": "succeeded", "model": {"id": MODEL,
                                  "checkpoint_revision": "not-provisioned",
                                  "runtime": "mock-stdlib-http"}, "task": task,
                                  "result": {
                                      "candidates": candidates,
                                      "score_semantics": "raw_similarity_not_probability",
                                      "preprocessing": {"mock": True},
                                  },
                                  "artifacts": [],
                                  "warnings": ["MOCK SCAFFOLD ONLY: no model inference is performed."],
                                  "timing_ms": 1})

if __name__ == "__main__":
    server = HTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
