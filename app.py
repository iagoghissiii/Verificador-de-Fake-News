import os
import re

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

from categorizer import categorize
from news_fetcher import fetch_news

app = Flask(__name__)

_model      = None
_vectorizer = None


def _load_models() -> None:
    global _model, _vectorizer
    if os.path.exists("models/fake_news_model.pkl") and \
       os.path.exists("models/tfidf_vectorizer.pkl"):
        _model      = joblib.load("models/fake_news_model.pkl")
        _vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        print("[OK] Modelos carregados com sucesso.")
    else:
        print("[AVISO] Modelos não encontrados. Execute: python train_model.py")


def _preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _predict(text: str) -> tuple[str | None, float | None]:
    if _model is None or _vectorizer is None:
        return None, None
    cleaned  = _preprocess(text)
    vec      = _vectorizer.transform([cleaned])
    label_id = int(_model.predict(vec)[0])
    decision = float(_model.decision_function(vec)[0])
    # Sigmoid sobre o valor absoluto → confiança entre ~50% e ~99%
    confidence = float(1 / (1 + np.exp(-abs(decision)))) * 100
    confidence = round(min(max(confidence, 50.0), 99.0), 1)
    return ("REAL" if label_id == 1 else "FAKE"), confidence


# ── Rotas ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", model_ready=_model is not None)


@app.route("/api/news")
def api_news():
    articles = fetch_news(max_per_feed=5)
    results  = []
    for art in articles:
        content = art["title"] + " " + art["summary"]
        verdict, confidence = _predict(content)
        results.append({
            **art,
            "category":   categorize(content),
            "verdict":    verdict,
            "confidence": confidence,
        })
    return jsonify(results)


@app.route("/api/verify", methods=["POST"])
def api_verify():
    text = (request.json or {}).get("text", "").strip()
    if not text:
        return jsonify({"error": "Texto vazio"}), 400
    verdict, confidence = _predict(text)
    return jsonify({
        "verdict":    verdict,
        "confidence": confidence,
        "category":   categorize(text),
    })


if __name__ == "__main__":
    _load_models()
    app.run(debug=True)
