"""
Coleta notícias de fontes confiáveis via RSS e salva como exemplos REAL
para retreino do modelo com dados atuais.
"""

import os
import re
import time
import hashlib
import feedparser

RSS_FEEDS = [
    {"url": "https://g1.globo.com/rss/g1/",                                   "source": "G1"},
    {"url": "https://feeds.folha.uol.com.br/emcimadahora/rss091.xml",         "source": "Folha"},
    {"url": "https://agenciabrasil.ebc.com.br/rss/ultimasnoticias/feed.rss",  "source": "AgBrasil"},
    {"url": "https://www.cnnbrasil.com.br/feed/",                              "source": "CNN"},
    {"url": "https://rss.uol.com.br/feed/noticias.xml",                       "source": "UOL"},
    {"url": "https://www.metropoles.com/feed",                                 "source": "Metropoles"},
    {"url": "https://noticias.r7.com/feed.xml",                                "source": "R7"},
    {"url": "https://www.estadao.com.br/rss/ultimas.xml",                      "source": "Estadao"},
]

HEADERS      = {"User-Agent": "Mozilla/5.0 (compatible; VerificadorFakeNews/1.0)"}
OUTPUT_DIR   = "data/true"
MAX_PER_FEED = 500  # pega tudo que o feed oferecer


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&\w+;", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    existing = set(os.listdir(OUTPUT_DIR))
    saved    = 0
    skipped  = 0

    print(f"Coletando notícias reais nos feeds RSS...\n")

    for feed_info in RSS_FEEDS:
        print(f"  → {feed_info['source']}", end="", flush=True)
        try:
            feed  = feedparser.parse(feed_info["url"], request_headers=HEADERS)
            count = 0
            for entry in feed.entries:
                if count >= MAX_PER_FEED:
                    break

                title   = clean(getattr(entry, "title",   ""))
                summary = clean(getattr(entry, "summary", ""))
                content = f"{title}\n\n{summary}".strip()

                if len(content) < 50:
                    continue

                uid  = hashlib.md5(content.encode()).hexdigest()
                fname = f"rss_{uid}.txt"

                if fname in existing:
                    skipped += 1
                    continue

                path = os.path.join(OUTPUT_DIR, fname)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)

                existing.add(fname)
                saved += 1
                count += 1

            print(f"  ({count} artigos)")
        except Exception as exc:
            print(f"  ERRO: {exc}")

        time.sleep(0.5)

    print(f"\nPronto!")
    print(f"  Salvos   : {saved}")
    print(f"  Já existiam : {skipped}")
    print(f"  Total em data/true/ : {len(os.listdir(OUTPUT_DIR))}")
    print(f"\nAgora execute:  python train_model.py")


if __name__ == "__main__":
    main()
