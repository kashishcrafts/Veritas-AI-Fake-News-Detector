"""Fetch the text of a public web page.

The hosted app will open any address a visitor types, so it refuses private
and local addresses, checks every redirect, and stops at a size limit.
"""

import ipaddress
import json
import socket
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

MAX_BYTES = 3_000_000


class ArticleError(Exception):
    """A message that can be shown to the visitor."""


def check_public(url):
    try:
        parts = urlparse(url)
        port = parts.port
    except ValueError as error:
        raise ArticleError("That is not a valid web address.") from error
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ArticleError("Enter a full web address that starts with https://")
    if port not in (None, 80, 443):
        raise ArticleError("Only normal web ports are allowed.")
    try:
        found = {info[4][0] for info in socket.getaddrinfo(parts.hostname, port or 443)}
    except (socket.gaierror, UnicodeError) as error:
        raise ArticleError("That website could not be found.") from error
    if not all(ipaddress.ip_address(address.split("%")[0]).is_global for address in found):
        raise ArticleError("That address is not a public website.")


def fetch(url, hops=4):
    url = url.strip()
    for _ in range(hops):
        check_public(url)
        try:
            with requests.get(url, timeout=12, stream=True, allow_redirects=False, headers={"User-Agent": "Mozilla/5.0 (Veritas article reader)"}) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise ArticleError(f"The website answered with error {response.status_code}. Paste the text instead.")
                if "html" not in response.headers.get("content-type", ""):
                    raise ArticleError("That address is not a web page.")
                body = b""
                for chunk in response.iter_content(65536):
                    body += chunk
                    if len(body) > MAX_BYTES:
                        break
                return extract(body)
        except (requests.RequestException, ValueError) as error:  # ValueError: a redirect to a malformed address
            raise ArticleError("The website did not respond. Paste the text instead.") from error
    raise ArticleError("That address redirects too many times.")


def stated_body(page):
    """The article text that many news sites publish for search engines (schema.org articleBody)."""
    for tag in page.find_all("script", type="application/ld+json"):
        try:
            waiting = [json.loads(tag.get_text(), strict=False)]
        except (ValueError, RecursionError):
            continue
        while waiting:
            item = waiting.pop()
            if isinstance(item, dict):
                body = item.get("articleBody")
                if isinstance(body, str) and len(body.split()) >= 40:
                    return BeautifulSoup(body, "html.parser").get_text(" ", strip=True)
                waiting += item.values()
            elif isinstance(item, list):
                waiting += item
    return ""


def paragraphs(scope):
    found = [p.get_text(" ", strip=True) for p in scope.find_all("p")]
    return "\n\n".join(p for p in found if len(p) >= 40)


def extract(markup):
    """Get the article and not the menus around it. The model reads only the first 90 words, so the start has to be right."""
    page = BeautifulSoup(markup, "html.parser")
    title = page.title.get_text(strip=True) if page.title else ""
    text = stated_body(page)
    for tag in page(["script", "style", "nav", "footer", "aside", "form", "figure"]):
        tag.decompose()
    text = text or max(map(paragraphs, page.find_all("article")), key=len, default="") or paragraphs(page.find("main") or page)
    if len(text.split()) < 40:
        raise ArticleError("There was not enough article text on that page. Paste the text instead.")
    return {"title": title, "text": text}
