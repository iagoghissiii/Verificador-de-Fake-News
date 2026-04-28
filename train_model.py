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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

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
    banner("1/6  Carregando dataset")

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
    banner("2/6  Pré-processamento")
    texts  = [t for t in texts if len(t) > 10]
    print(f"\n  Artigos aproveitados : {len(texts):,}")
    print(f"  Stop words PT-BR     : {len(STOPWORDS_PT)} termos removidos")

    # ── 3. Divisão treino / teste ─────────────────────────────────
    banner("3/6  Divisão treino / teste  (80 / 20)")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    print(f"\n  Treino : {len(X_train):,} artigos")
    print(f"  Teste  : {len(X_test):,}  artigos")

    # ── 4. Vetorização TF-IDF ─────────────────────────────────────
    banner("4/6  Vetorização TF-IDF")
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 3),
        stop_words=list(STOPWORDS_PT),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)
    print(f"\n  Vocabulário gerado : {len(vectorizer.vocabulary_):,} termos")
    print(f"  n-grams            : unigrams + bigrams + trigrams")
    print(f"  max_features       : 50.000")
    print(f"  max_df             : 0.95 (ignora termos em >95% dos docs)")

    # ── 5. Treino do classificador com calibração ─────────────────
    banner("5/6  Treinando LogisticRegression + Calibração")

    # Modelo base com regularização ajustada
    base_clf = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=42,
        n_jobs=-1,
        solver="saga",
        class_weight="balanced",  # Compensa desbalanceamento entre fake/real
    )

    # Calibração isotônica para probabilidades mais confiáveis
    # Isso garante que quando o modelo diz 80% de confiança, ele acerta ~80% das vezes
    clf = CalibratedClassifierCV(
        estimator=base_clf,
        method="isotonic",
        cv=5,
    )
    clf.fit(X_train_tfidf, y_train)
    print("\n  Treinamento concluído.")
    print("  Calibração isotônica aplicada (5-fold CV)")

    # ── Validação cruzada ─────────────────────────────────────────
    banner("5.5  Validação cruzada (5-fold)")
    cv_scores = cross_val_score(base_clf, X_train_tfidf, y_train, cv=5, scoring="accuracy")
    print(f"\n  Acurácias por fold  : {[f'{s*100:.1f}%' for s in cv_scores]}")
    print(f"  Média ± Desvio      : {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ── Avaliação ─────────────────────────────────────────────────
    banner("6/6  Resultados no conjunto de teste")
    y_pred = clf.predict(X_test_tfidf)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n  Acurácia geral : {acc * 100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=["FAKE", "REAL"]))

    cm = confusion_matrix(y_test, y_pred)
    print("  Matriz de Confusão:")
    print(f"  {'':20s}  Previsto FAKE  Previsto REAL")
    print(f"  {'Real FAKE':20s}  {cm[0][0]:>13,}  {cm[0][1]:>12,}")
    print(f"  {'Real REAL':20s}  {cm[1][0]:>13,}  {cm[1][1]:>12,}")

    # ── Verificar calibração das probabilidades ──────────────────
    banner("Análise de Calibração")
    y_proba = clf.predict_proba(X_test_tfidf)
    high_conf = np.max(y_proba, axis=1) >= 0.80
    mid_conf  = (np.max(y_proba, axis=1) >= 0.50) & (np.max(y_proba, axis=1) < 0.80)
    low_conf  = np.max(y_proba, axis=1) < 0.50

    if high_conf.sum() > 0:
        acc_high = accuracy_score(y_test[high_conf] if isinstance(y_test, np.ndarray) else np.array(y_test)[high_conf],
                                  y_pred[high_conf])
        print(f"\n  Confiança >= 80%  : {high_conf.sum():,} amostras, acurácia {acc_high*100:.1f}%")
    if mid_conf.sum() > 0:
        y_test_arr = np.array(y_test)
        acc_mid = accuracy_score(y_test_arr[mid_conf], y_pred[mid_conf])
        print(f"  Confiança 50-80%  : {mid_conf.sum():,} amostras, acurácia {acc_mid*100:.1f}%")
    if low_conf.sum() > 0:
        y_test_arr = np.array(y_test)
        acc_low = accuracy_score(y_test_arr[low_conf], y_pred[low_conf])
        print(f"  Confiança < 50%   : {low_conf.sum():,} amostras, acurácia {acc_low*100:.1f}%")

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
