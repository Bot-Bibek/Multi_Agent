import os
import re
from urllib.parse import urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_community.tools import tool
from readability import Document
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

MAX_CHARS = 15000  # keep output within a sensible LLM context size


def _clean(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _bs4_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(
        ["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]
    ):
        tag.decompose()
    return _clean(soup.get_text(separator="\n"))


# Web Search Tools
@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns titles, URLs and snippets."""
    result = tavily.search(query=query, max_results=5)

    out = []
    for r in result["results"]:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:400]}\n"
        )
    return "\n----\n".join(out)



# Web Scrapper Tool
@tool
def scrape_url(url: str) -> str:
    """Scrape and return the full readable text content of a web page given its URL.
    Use this after web_search when you need the complete content of a page."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return f"Error: invalid URL '{url}'. It must start with http:// or https://"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        return f"Error fetching {url}: {e}"

    content_type = resp.headers.get("Content-Type", "")
    if "html" not in content_type and "text" not in content_type:
        return f"Error: unsupported content type '{content_type}' for {url}"

    html = resp.text
    title, text = "", ""

    # 1) trafilatura: best main-content extraction
    try:
        text = (
            trafilatura.extract(
                html,
                url=url,
                include_comments=False,
                include_tables=True,
                include_links=False,
            )
            or ""
        )
        meta = trafilatura.extract_metadata(html)
        if meta and meta.title:
            title = meta.title
    except Exception:
        pass

    # 2) readability fallback
    if len(text) < 200:
        try:
            doc = Document(html)
            title = title or doc.short_title()
            text = _bs4_text(doc.summary())
        except Exception:
            pass

    # 3) plain BeautifulSoup fallback
    if len(text) < 200:
        text = _bs4_text(html)
        if not title:
            soup = BeautifulSoup(html, "html.parser")
            title = (
                soup.title.string.strip() if soup.title and soup.title.string else ""
            )

    if not text:
        return f"Could not extract any content from {url} (the page may be JavaScript-rendered)."

    text = _clean(text)
    truncated = len(text) > MAX_CHARS
    text = text[:MAX_CHARS]

    return (
        f"Title: {title or 'N/A'}\n"
        f"URL: {url}\n\n"
        f"{text}"
        f"{chr(10) + chr(10) + '[Content truncated]' if truncated else ''}"
    )



