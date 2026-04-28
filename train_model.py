"""
Treino do modelo de detecção de Fake News
==========================================
Dataset: Fake.Br Corpus (PT-BR)
Repositório: https://github.com/roneysco/Fake.br-Corpus

Como obter o dataset:
  1. Acesse: https://github.com/roneysco/Fake.br-Corpus
  2. Clique em "Code" > "Download ZIP" e extraia
  3. Dentro do ZIP, localize a pasta: full_texts/
  4. Copie as subpastas fake/ e true/ para dentro de data/
     Estrutura esperada:
       data/
         fake/   <- arquivos .txt de notícias falsas
         true/   <- arquivos .txt de notícias reais

  5. Execute: python train_model.py
"""

import os
import re
import sys

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

FAKE_DIR   = "data/fake"
TRUE_DIR   = "data/true"
MODEL_PATH = "models/fake_news_model.pkl"
VEC_PATH   = "models/tfidf_vectorizer.pkl"

# Stop words básicas em português para melhorar a vetorização
STOPWORDS_PT = {
    "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com",
    "uma", "os", "no", "se", "na", "por", "mais", "as", "dos", "como",
    "mas", "ao", "ele", "das", "à", "seu", "sua", "ou", "quando", "muito",
    "nos", "já", "eu", "também", "só", "pelo", "pela", "até", "isso",
    "ela", "entre", "depois", "sem", "mesmo", "aos", "seus", "quem",
    "nas", "me", "esse", "eles", "você", "essa", "num", "nem", "suas",
    "meu", "às", "minha", "numa", "pelos", "elas", "havia", "seja",
    "qual", "será", "nós", "tenho", "lhe", "deles", "essas", "esses",
    "pelas", "este", "dele", "tu", "te", "vocês", "vos", "lhes", "meus",
    "minhas", "teu", "tua", "teus", "tuas", "nosso", "nossa", "nossos",
    "nossas", "foi", "são", "tem", "para", "sobre", "estar", "tinha",
    "com", "não", "isso", "aqui", "então", "foi", "ser", "têm",
}


def preprocess(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-záàâãéèêíïóôõöúüçñ\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_texts_from_folder(folder: str, label: int) -> tuple[list, list]:
    texts, labels = [], []
    for fname in os.listdir(folder):
        if not fname.endswith(".txt"):
            continue
        path = os.path.join(folder, fname)
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
            if len(content) > 20:
                texts.append(preprocess(content))
                labels.append(label)
        except Exception:
            continue
    return texts, labels


def banner(msg: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {msg}")
    print(f"{'─' * 60}")


def main() -> None:
    print("=" * 60)
    print("   VERIFICADOR DE FAKE NEWS — TREINO DO MODELO")
    print("   Dataset: Fake.Br Corpus (Português BR)")
    print("=" * 60)

    # ── 1. Verificar pastas ───────────────────────────────────────
    banner("1/5  Carregando dataset")

    missing = [d for d in [FAKE_DIR, TRUE_DIR] if not os.path.isdir(d)]
    if missing:
        print(f"\n  [ERRO] Pasta(s) não encontrada(s): {missing}")
        print("\n  Instruções para obter o dataset Fake.Br Corpus:")
        print("    1. Acesse  https://github.com/roneysco/Fake.br-Corpus")
        print("    2. Clique em Code > Download ZIP  e extraia")
        print("    3. Dentro do ZIP, entre na pasta  full_texts/")
        print("    4. Copie as pastas  fake/  e  true/  para dentro de  data/")
        print("\n  Estrutura esperada:")
        print("    data/")
        print("      fake/   (arquivos .txt)")
        print("      true/   (arquivos .txt)")
        print("\n  Depois execute novamente: python train_model.py")
        sys.exit(1)

    fake_texts, fake_labels = load_texts_from_folder(FAKE_DIR, label=0)
    true_texts, true_labels = load_texts_from_folder(TRUE_DIR, label=1)

    texts  = fake_texts + true_texts
    labels = fake_labels + true_labels

    fake_n = len(fake_texts)
    real_n = len(true_texts)
    total  = len(texts)

    print(f"\n  Arquivos carregados com sucesso")
    print(f"  Total de artigos   : {total:>10,}")
    print(f"  Notícias FALSAS    : {fake_n:>10,}  ({fake_n/total*100:.1f}%)")
    print(f"  Notícias REAIS     : {real_n:>10,}  ({real_n/total*100:.1f}%)")

    # ── 2. Pré-processamento ──────────────────────────────────────
    banner("2/5  Pré-processamento")
    texts  = [t for t in texts if len(t) > 10]
    print(f"\n  Artigos aproveitados : {len(texts):,}")
    print(f"  Stop words PT-BR     : {len(STOPWORDS_PT)} termos removidos")

    # ── 3. Divisão treino / teste ─────────────────────────────────
    banner("3/5  Divisão treino / teste  (80 / 20)")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    print(f"\n  Treino : {len(X_train):,} artigos")
    print(f"  Teste  : {len(X_test):,}  artigos")

    # ── 4. Vetorização TF-IDF ─────────────────────────────────────
    banner("4/5  Vetorização TF-IDF")
    vectorizer = TfidfVectorizer(
        max_features=30_000,
        ngram_range=(1, 2),
        stop_words=list(STOPWORDS_PT),
        min_df=2,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    print(f"\n  Vocabulário gerado : {len(vectorizer.vocabulary_):,} termos")
    print(f"  n-grams            : unigrams + bigrams")
    print(f"  max_features       : 30.000")

    # ── 5. Treino do classificador ────────────────────────────────
    banner("5/5  Treinando PassiveAggressiveClassifier")
    clf = PassiveAggressiveClassifier(max_iter=100, random_state=42, n_jobs=-1)
    clf.fit(X_train_tfidf, y_train)
    print("\n  Treinamento concluído.")

    # ── Avaliação ─────────────────────────────────────────────────
    banner("Resultados")
    y_pred = clf.predict(X_test_tfidf)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n  Acurácia geral : {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

    cm = confusion_matrix(y_test, y_pred)
    print("  Matriz de Confusão:")
    print(f"  {'':20s}  Previsto FAKE  Previsto REAL")
    print(f"  {'Real FAKE':20s}  {cm[0][0]:>13,}  {cm[0][1]:>12,}")
    print(f"  {'Real REAL':20s}  {cm[1][0]:>13,}  {cm[1][1]:>12,}")

    # ── Salvar modelos ────────────────────────────────────────────
    banner("Salvando modelos")
    os.makedirs("models", exist_ok=True)
    joblib.dump(clf,        MODEL_PATH)
    joblib.dump(vectorizer, VEC_PATH)

    print(f"\n  Salvo: {MODEL_PATH}")
    print(f"  Salvo: {VEC_PATH}")

    print("\n" + "=" * 60)
    print("  MODELO PRONTO!  Execute agora:  python app.py")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
