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
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)          # remove tags HTML
    text = re.sub(r"&\w+;", " ", text)             # remove HTML entities (&amp; etc)
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-záàâãéèêíïóôõöúüçñ\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Fontes confiáveis (veículos jornalísticos reconhecidos) ───────────────────
TRUSTED_SOURCES = {
    "g1", "folha de sp", "folha", "agência brasil", "cnn brasil",
    "uol", "metrópoles", "r7", "estadão", "bbc", "reuters",
    "associated press", "ap", "globo", "valor econômico",
    "band", "sbt", "record", "gazeta do povo",
}


# ── Padrões típicos de fake news (heurísticas linguísticas) ──────────────────
FAKE_PATTERNS = [
    r"\b(urgente|bomba|chocante|inacreditável|impressionante)\b",
    r"\b(eles não querem que você saiba|a mídia esconde)\b",
    r"\b(compartilhe antes que apaguem|veja antes que removam)\b",
    r"\b(cura milagrosa|remédio proibido|cientistas confirmam)\b",
    r"\b(descubra o que|você não vai acreditar|ninguém esperava)\b",
    r"\b(a verdade sobre|o que não te contam|segredo revelado)\b",
    r"!!!",
    r"\?\?\?",
    r"[A-ZÁÀÂÃÉÈÊÍÏÓÔÕÖÚÜÇÑ]{10,}",  # MUITAS LETRAS MAIÚSCULAS
]

REAL_PATTERNS = [
    r"\b(segundo|conforme|de acordo com|informou|disse|afirmou)\b",
    r"\b(ministério|secretaria|tribunal|governo|senado|câmara)\b",
    r"\b(pesquisa|estudo|levantamento|dados|estatística)\b",
    r"\b(entrevista|declarou|comunicado|nota oficial)\b",
    r"\b(agência|reuters|associated press|ibge|ipea)\b",
    r"\b(publicou|relatório|resolução|despacho|portaria)\b",
    r"\b(apuração|investigação|inquérito|processo|decisão)\b",
]


def _analyze_linguistic_patterns(text: str) -> float:
    """
    Retorna um score entre -1.0 (muito fake) e +1.0 (muito real)
    baseado em padrões linguísticos.
    """
    text_lower = text.lower()
    fake_hits = sum(1 for p in FAKE_PATTERNS if re.search(p, text, re.IGNORECASE))
    real_hits = sum(1 for p in REAL_PATTERNS if re.search(p, text_lower))

    total = fake_hits + real_hits
    if total == 0:
        return 0.0

    # Score normalizado: positivo = tende a real, negativo = tende a fake
    return (real_hits - fake_hits) / total


def _is_trusted_source(source: str) -> bool:
    """Verifica se a fonte é um veículo jornalístico reconhecido."""
    if not source:
        return False
    source_lower = source.lower().strip()
    for trusted in TRUSTED_SOURCES:
        if trusted in source_lower or source_lower in trusted:
            return True
    return False


def _predict(text: str, source: str = "") -> tuple[str | None, float | None]:
    """
    Classificação inteligente com lógica adaptativa:

    O modelo ML (Fake.Br Corpus) detecta padrões linguísticos de fake news
    brasileiras. Porém, ele pode se confundir com notícias reais de estilo
    diferente do corpus de treino.

    Estratégia:
    - Se a fonte é CONFIÁVEL (G1, Folha, etc.):
        → O modelo ML precisa ter convicção MUITO ALTA (>= 85%) de que é fake
          para contradizer a fonte. Caso contrário, é classificado como REAL.
    - Se a fonte é DESCONHECIDA:
        → O modelo ML tem peso total, combinado com análise linguística.
    - A confiança SEMPRE reflete a certeza na classificação escolhida.
    """
    if _model is None or _vectorizer is None:
        return None, None

    cleaned = _preprocess(text)
    vec     = _vectorizer.transform([cleaned])
    proba   = _model.predict_proba(vec)[0]   # [p_fake, p_real]

    p_fake_ml = float(proba[0])
    p_real_ml = float(proba[1])

    # ── Análise linguística ───────────────────────────────────────────────────
    ling_score = _analyze_linguistic_patterns(text)  # -1 (fake) a +1 (real)

    # ── Fonte confiável? ──────────────────────────────────────────────────────
    trusted = _is_trusted_source(source)

    if trusted:
        # ── NOTÍCIA DE FONTE CONFIÁVEL ────────────────────────────────────────
        # Fontes reconhecidas (G1, Folha, CNN Brasil, etc.) são jornalismo
        # profissional. NUNCA classificar como FAKE — no máximo INCERTO
        # quando o modelo ML tem convicção extrema + padrões linguísticos
        # suspeitos. O dataset Fake.Br Corpus não cobre bem notícias atuais
        # de fontes confiáveis, causando falsos positivos.

        if p_fake_ml >= 0.95 and ling_score < -0.3:
            # ML extremamente confiante de fake + múltiplos padrões de fake news
            # → INCERTO (nunca FAKE para fonte confiável)
            confidence = round(50.0 + min(abs(ling_score), 1.0) * 15.0, 1)
            return "INCERTO", min(confidence, 65.0)

        else:
            # Fonte confiável → REAL
            # Confiança: baseline alto + bônus do ML e linguística
            base_conf = 70.0
            ml_bonus  = max(0, (p_real_ml - 0.20) * 20.0)  # até +16 do ML
            ling_bonus = max(0, ling_score * 8.0)           # até +8 da linguística
            confidence = round(min(base_conf + ml_bonus + ling_bonus, 95.0), 1)
            return "REAL", confidence

    else:
        # ── NOTÍCIA SEM FONTE RECONHECIDA ─────────────────────────────────────
        # Sem fonte confiável, o modelo ML tem peso dominante.
        # Combinamos ML (70%) + linguística (30%).

        ling_normalized = (ling_score + 1.0) / 2.0  # -1..+1 → 0..1
        combined_real = 0.70 * p_real_ml + 0.30 * ling_normalized

        THRESHOLD_REAL = 0.55
        THRESHOLD_FAKE = 0.45

        if combined_real >= THRESHOLD_REAL:
            raw_conf = 50.0 + (combined_real - THRESHOLD_REAL) / (1.0 - THRESHOLD_REAL) * 45.0
            confidence = round(min(max(raw_conf, 50.0), 95.0), 1)
            return "REAL", confidence

        elif combined_real <= THRESHOLD_FAKE:
            raw_conf = 50.0 + (THRESHOLD_FAKE - combined_real) / THRESHOLD_FAKE * 45.0
            confidence = round(min(max(raw_conf, 50.0), 95.0), 1)
            return "FAKE", confidence

        else:
            dist_from_center = abs(combined_real - 0.50) / 0.05
            raw_conf = 50.0 + (1.0 - min(dist_from_center, 1.0)) * 25.0
            confidence = round(min(max(raw_conf, 50.0), 75.0), 1)
            return "INCERTO", confidence


# ── Rotas ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", model_ready=_model is not None)


def _strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&\w+;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@app.route("/api/news")
def api_news():
    articles = fetch_news(max_per_feed=5)
    results  = []
    for art in articles:
        clean_summary = _strip_html(art["summary"])
        content       = art["title"] + " " + clean_summary
        verdict, confidence = _predict(content, source=art.get("source", ""))
        results.append({
            **art,
            "summary":    clean_summary,
            "category":   categorize(content),
            "verdict":    verdict,
            "confidence": confidence,
        })
    return jsonify(results)


if __name__ == "__main__":
    _load_models()
    app.run(debug=True)
