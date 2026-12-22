from http.server import BaseHTTPRequestHandler
import json
import math
import os
import re
from collections import Counter

# Global cache for Warm Start (loads once per serverless container)
MODEL_DATA = None
TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


def load_model():
    global MODEL_DATA
    if MODEL_DATA is None:
        model_path = os.path.join(os.path.dirname(__file__), "model_weights.json")
        with open(model_path, "r", encoding="utf-8") as f:
            MODEL_DATA = json.load(f)
    return MODEL_DATA


def predict_message(text: str):
    data = load_model()
    vocab = data["vocabulary"]
    idf = data["idf"]
    coef = data["coef"]
    intercept = data["intercept"]

    # 1. Tokenize & compute TF-IDF weights (identical to Scikit-Learn TfidfVectorizer)
    tokens = TOKEN_PATTERN.findall(text.lower())
    counts = Counter(tokens)

    tfidf_weights = {}
    for token, tf in counts.items():
        idx = vocab.get(token)
        if idx is not None:
            tfidf_weights[idx] = tf * idf[idx]

    # 2. L2 Normalization
    norm = math.sqrt(sum(w * w for w in tfidf_weights.values()))
    z = intercept
    if norm > 0:
        for idx, w in tfidf_weights.items():
            z += coef[idx] * (w / norm)

    # 3. Logistic Regression Sigmoid: P(y=1|x) = 1 / (1 + e^-z)
    prob_spam = 1.0 / (1.0 + math.exp(-max(min(z, 500), -500)))
    is_spam = prob_spam >= 0.5
    label = "SPAM" if is_spam else "HAM"
    confidence = round((prob_spam if is_spam else (1.0 - prob_spam)) * 100, 2)

    return {
        "status": "success",
        "classification": label,
        "is_spam": is_spam,
        "confidence": confidence,
        "spam_probability": round(prob_spam * 100, 2),
        "input_text": text,
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code, payload):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_OPTIONS(self):
        self._send_json(200, {"message": "CORS preflight OK"})

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            raw_body = self.rfile.read(content_length).decode("utf-8")
            body = json.loads(raw_body) if raw_body else {}

            text = (body.get("text") or body.get("message") or "").strip()
            if not text:
                self._send_json(400, {"error": "Please enter a message to classify."})
                return

            result = predict_message(text)
            self._send_json(200, result)
        except Exception as e:
            self._send_json(500, {"error": f"Inference Error: {str(e)}"})