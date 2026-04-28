import feedparser
import hashlib
from datetime import datetime

RSS_FEEDS = [
    {"url": "https://g1.globo.com/rss/g1/",                                    "source": "G1"},
    {"url": "https://feeds.folha.uol.com.br/emcimadahora/rss091.xml",          "source": "Folha de SP"},
    {"url": "https://agenciabrasil.ebc.com.br/rss/ultimasnoticias/feed.rss",   "source": "Agência Brasil"},
    {"url": "https://www.cnnbrasil.com.br/feed/",                               "source": "CNN Brasil"},
    {"url": "https://rss.uol.com.br/feed/noticias.xml",                        "source": "UOL"},
    {"url": "https://www.metropoles.com/feed",                                  "source": "Metrópoles"},
    {"url": "https://noticias.r7.com/feed.xml",                                 "source": "R7"},
    {"url": "https://www.estadao.com.br/rss/ultimas.xml",                       "source": "Estadão"},
]

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; VerificadorFakeNews/1.0)"}


def _parse_date(entry) -> str:
    if hasattr(entry, "published_parsed") and entry.published_parsed:
        try:
            return datetime(*entry.published_parsed[:6]).strftime("%d/%m/%Y %H:%M")
        except Exception:
            pass
    return "Recente"


def fetch_news(max_per_feed: int = 5) -> list[dict]:
    articles = []
    seen: set[str] = set()

    for feed_info in RSS_FEEDS:
        try:
            feed = feedparser.parse(
                feed_info["url"],
                request_headers=HEADERS,
            )
            count = 0
            for entry in feed.entries:
                if count >= max_per_feed:
                    break

                title   = getattr(entry, "title",   "").strip()
                summary = getattr(entry, "summary", "").strip()
                link    = getattr(entry, "link",    "").strip()

                if not title or not summary:
                    continue

                uid = hashlib.md5(title.encode()).hexdigest()
                if uid in seen:
                    continue
                seen.add(uid)

                articles.append({
                    "title":     title,
                    "summary":   summary,
                    "link":      link,
                    "source":    feed_info["source"],
                    "published": _parse_date(entry),
                })
                count += 1

        except Exception as exc:
            print(f"[AVISO] Falha ao buscar {feed_info['source']}: {exc}")

    return articles
