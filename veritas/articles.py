"""Article extraction from URLs.

newspaper3k is tried first because it gives clean metadata. If it is not
installed, we fall back to a plain requests fetch and rough paragraph
scraping. Both paths are optional, so the app still runs without them.
"""

import html
import re
from urllib.parse import urlparse

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None


def extract_article(url: str) -> dict:
    url = (url or "").strip()
    if not url:
        return {"ok": False, "error": "Please enter a valid URL."}

    try:
        from newspaper import Article  # type: ignore

        article = Article(url)
        article.download()
        article.parse()
        return {
            "ok": True,
            "title": getattr(article, "title", "") or "",
            "authors": getattr(article, "authors", []) or [],
            "publish_date": getattr(article, "publish_date", None),
            "text": getattr(article, "text", "") or "",
        }
    except ImportError:
        pass
    except Exception:
        # newspaper can fail on network or anti-bot issues; the lightweight
        # scraper below is the second chance, and it reports any failure.
        pass

    return _fallback_extract(url)


def _fallback_extract(url: str) -> dict:
    if requests is None:
        return {
            "ok": False,
            "error": "URL extraction requires 'newspaper3k' (recommended) or 'requests'. Please install newspaper3k.",
        }

    resp = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    paragraphs = re.findall(r"<p[^>]*>(.*?)</p>", resp.text, flags=re.IGNORECASE | re.DOTALL)

    cleaned = []
    for p in paragraphs:
        p = re.sub(r"<[^>]+>", " ", p)
        p = html.unescape(p)
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 40:
            cleaned.append(p)

    text = "\n\n".join(cleaned).strip()
    if not text:
        return {
            "ok": False,
            "error": "Unable to extract article content from this URL. Try installing newspaper3k or paste the article text directly.",
        }
    return {
        "ok": True,
        "title": "",
        "authors": [],
        "publish_date": None,
        "text": text,
    }


def guess_source_from_url(url: str) -> str:
    domain = urlparse(url or "").netloc.lower().replace("www.", "")
    if not domain:
        return ""
    if "bbc." in domain:
        return "BBC"
    if "reuters." in domain:
        return "Reuters"
    if "cnn." in domain:
        return "CNN"
    if "theguardian." in domain or "guardian." in domain:
        return "The Guardian"
    if "nytimes." in domain:
        return "New York Times"
    return domain.split(".")[0].title()
