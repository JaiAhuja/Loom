"""Safe, dependency-free fetching and text extraction for public web articles."""

from __future__ import annotations

import html
import http.client
import ipaddress
import re
import socket
import ssl
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urlparse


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


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS connection that dials a validated IP but verifies the URL host."""

    def __init__(self, ip_address: str, server_hostname: str, port: int, timeout: float):
        super().__init__(ip_address, port=port, timeout=timeout, context=ssl.create_default_context())
        self._server_hostname = server_hostname

    def connect(self):
        self.sock = self._create_connection((self.host, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(self.sock, server_hostname=self._server_hostname)


def _validate_public_url(url: str) -> tuple[str, str]:
    """Validate a URL and resolve it to one globally routable IP address."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise WebArticleError("Enter a complete public http(s) URL.")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
        ip_addresses = {address[4][0] for address in addresses}
        if not ip_addresses or any(not ipaddress.ip_address(ip).is_global for ip in ip_addresses):
            raise WebArticleError("Only globally routable URLs are allowed.")
    except socket.gaierror as exc:
        raise WebArticleError(f"Could not resolve {parsed.hostname}.") from exc
    return parsed.geturl(), sorted(ip_addresses)[0]


def _fetch_pinned(url: str, ip_address: str, max_bytes: int, timeout: float = 15):
    """Fetch without redirects, using a direct connection to *ip_address*.

    The Host header and TLS SNI retain the original hostname, so virtual-hosted
    sites work while DNS cannot be rebound between validation and connection.
    """
    parsed = urlparse(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    host_header = parsed.hostname or ""
    if parsed.port and parsed.port not in {80, 443}:
        host_header = f"{host_header}:{parsed.port}"
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    connection = (
        _PinnedHTTPSConnection(ip_address, parsed.hostname or "", port, timeout)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(ip_address, port=port, timeout=timeout)
    )
    try:
        connection.request(
            "GET",
            target,
            headers={"Host": host_header, "User-Agent": "Loom research reader/1.0"},
        )
        response = connection.getresponse()
        if 300 <= response.status < 400:
            raise WebArticleError("Redirects are not allowed for web article ingestion.")
        return response.status, response.headers, response.read(max_bytes + 1)
    finally:
        connection.close()


def fetch_web_article(url: str, max_bytes: int = 5_000_000) -> WebArticle:
    """Fetch one public HTML article and return its readable text.

    This intentionally does not execute JavaScript. Pages rendered entirely in
    the browser should be saved as HTML/PDF and uploaded instead.
    """
    url, ip_address = _validate_public_url(url)
    try:
        status, headers, raw = _fetch_pinned(url, ip_address, max_bytes)
        if not 200 <= status < 300:
            raise WebArticleError(f"The article returned HTTP {status}.")
        content_type = headers.get_content_type()
        if content_type not in {"text/html", "application/xhtml+xml"}:
            raise WebArticleError("The URL must serve an HTML article page.")
        if len(raw) > max_bytes:
            raise WebArticleError("The page is too large to ingest (limit: 5 MB).")
        charset = headers.get_content_charset() or "utf-8"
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
