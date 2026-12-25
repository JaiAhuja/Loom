"""Unit tests for public web article ingestion support."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.services.ingestion.web import WebArticle, WebArticleError, _ArticleParser, _validate_public_url


pytestmark = pytest.mark.unit


def test_html_parser_excludes_navigation_and_scripts():
    parser = _ArticleParser()
    parser.feed(
        "<title>Example</title><nav>menu</nav><article><h1>Heading</h1>"
        "<p>Useful text</p></article><script>bad()</script>"
    )
    text = "".join(parser.parts)
    assert parser.title == "Example"
    assert "Useful text" in text
    assert "menu" not in text
    assert "bad" not in text


def test_web_processor_builds_retrieval_chunks_without_pdf_converter():
    from src.services.retrieval.processor import DocumentProcessor

    processor = DocumentProcessor()
    article = WebArticle(
        "https://engineering.example.com/post",
        "A platform story",
        "A useful paragraph.\n\n" * 100,
        "engineering.example.com",
    )
    result = processor.process_web_article(
        article, extra_metadata={"document_id": "example-post", "source_md5": "abc", "ingest_id": "batch"}
    )
    assert result["paper_title"] == "A platform story"
    assert result["chunks"]
    assert all(chunk.metadata["source_type"] == "web_article" for chunk in result["chunks"])
    assert all(chunk.metadata["document_id"] == "example-post" for chunk in result["chunks"])


def test_service_indexes_a_fetched_web_article():
    from src.services.ingestion.service import IngestionService

    article = WebArticle(
        "https://engineering.example.com/post",
        "Platform story",
        "Useful text.\n\n" * 100,
        "engineering.example.com",
    )
    processor = MagicMock()
    processor.process_web_article.return_value = {
        "paper_title": "Platform story",
        "chunks": [SimpleNamespace(metadata={"chunk_type": "content"})],
    }
    store = MagicMock()
    store.is_document_indexed.return_value = False
    with patch("src.services.ingestion.service.fetch_web_article", return_value=article):
        result = IngestionService(processor, store).ingest_web_urls([article.url], model=None)
    assert result.succeeded == 1
    store.add_documents.assert_called_once()


def test_web_fetch_rejects_non_http_urls():
    from src.services.ingestion.web import fetch_web_article

    with pytest.raises(WebArticleError):
        fetch_web_article("file:///etc/passwd")


def test_url_validation_rejects_private_or_non_global_addresses(monkeypatch):
    monkeypatch.setattr(
        "src.services.ingestion.web.socket.getaddrinfo",
        lambda *_: [(None, None, None, None, ("169.254.169.254", 0))],
    )
    with pytest.raises(WebArticleError, match="globally routable"):
        _validate_public_url("http://example.com/article")
