"""Safe, dependency-free fetching and text extraction for public web articles."""

from __future__ import annotations

import html
import ipaddress
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class WebArticleError(ValueError):
    """Raised when a URL cannot safely be fetched as an article."""


@dataclass(frozen=True)
class WebArticle:
    url: str
    title: str
    text: str
    publisher: str


class _ArticleParser(HTMLParser):
    """Extract readable text while dropping scripts, styles, and navigation."""

    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"}
    _BLOCK = {"p", "div", "section", "article", "li", "h1", "h2", "h3", "h4", "pre", "blockquote"}

    def __init__(self):
        super().__init__()
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self._SKIP:
            self._skip_depth += 1
        if not self._skip_depth and tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        if not self._skip_depth and tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if not self._skip_depth:
            self.parts.append(data)


def _validate_public_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise WebArticleError("Enter a complete public http(s) URL.")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise WebArticleError("Local or private network URLs are not allowed.")
    except socket.gaierror as exc:
        raise WebArticleError(f"Could not resolve {parsed.hostname}.") from exc
    return parsed.geturl()


def fetch_web_article(url: str, max_bytes: int = 5_000_000) -> WebArticle:
    """Fetch one public HTML article and return its readable text.

    This intentionally does not execute JavaScript. Pages rendered entirely in
    the browser should be saved as HTML/PDF and uploaded instead.
    """
    url = _validate_public_url(url)
    request = Request(url, headers={"User-Agent": "Loom research reader/1.0"})
    try:
        with urlopen(request, timeout=15) as response:
            content_type = response.headers.get_content_type()
            if content_type not in {"text/html", "application/xhtml+xml"}:
                raise WebArticleError("The URL must serve an HTML article page.")
            raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise WebArticleError("The page is too large to ingest (limit: 5 MB).")
            charset = response.headers.get_content_charset() or "utf-8"
    except WebArticleError:
        raise
    except Exception as exc:
        raise WebArticleError(f"Could not fetch the article: {exc}") from exc
    parser = _ArticleParser()
    parser.feed(raw.decode(charset, errors="replace"))
    text = re.sub(r"[ \t]+", " ", html.unescape("".join(parser.parts)))
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    if len(text) < 200:
        raise WebArticleError("The page did not contain enough readable article text.")
    hostname = urlparse(url).hostname or "web"
    return WebArticle(
        url=url, title=" ".join(parser.title.split()), text=text, publisher=hostname.removeprefix("www.")
    )
