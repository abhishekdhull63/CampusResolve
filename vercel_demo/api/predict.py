"""HTTP adapter for the same classifier used by the local Streamlit app."""
import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler

from classifier import MAX_LENGTH, load_deployed, predict

# Allow UTF-8 and JSON escaping overhead while bounding request reads.
MAX_BODY = MAX_LENGTH * 12 + 128


@lru_cache(maxsize=1)
def resources():
    model, policy, _ = load_deployed()
    return model, policy


class handler(BaseHTTPRequestHandler):
    def send_json(self, code, data):
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        self.send_response(405)
        self.send_header("Allow", "POST")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "Send the request as JSON."})
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.send_json(400, {"error": "A request body is required."})
        if length <= 0:
            return self.send_json(400, {"error": "A request body is required."})
        if length > MAX_BODY:
            return self.send_json(413, {"error": "The request body is too large."})
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return self.send_json(400, {"error": "The request body must be valid JSON."})
        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
            return self.send_json(400, {"error": "Provide a student request as text."})
        try:
            model, policy = resources()
        except (OSError, ValueError):
            self.log_error("Unable to load the deployed model")
            return self.send_json(503, {"error": "The model is temporarily unavailable."})
        try:
            result = predict(model, data["text"], policy)
        except ValueError as error:
            return self.send_json(400, {"error": str(error)})
        return self.send_json(200, result)
