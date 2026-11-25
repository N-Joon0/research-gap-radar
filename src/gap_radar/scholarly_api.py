"""Rate-limited, cached HTTP access to Crossref, OpenAlex, Semantic Scholar and arXiv."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

from .storage import read_json, write_json

TITLE_MATCH_THRESHOLD = 0.90  # normalized-title similarity required to accept a lookup result
_MISS = "__http_404__"


class HttpError(RuntimeError):
    """A request failed after retries (rate limit, server error, no connection)."""


class OfflineMiss(HttpError):
    """Offline mode and the response is not in the HTTP cache."""


# ---------------------------------------------------------------------------
# Title similarity
# ---------------------------------------------------------------------------


def normalize_title(title: str) -> str:
    title = re.sub(r"<[^>]+>", " ", title)  # Crossref titles may contain markup
    return " ".join(re.findall(r"[a-z0-9]+", title.casefold()))


def title_similarity(a: str, b: str) -> float:
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------


class HttpClient:
    def __init__(
        self,
        *,
        cache_path: str | Path | None,
        contact_email: str | None = None,
        min_interval: float = 1.5,
        max_retries: int = 3,
        offline: bool = False,
        opener: Callable[[urllib.request.Request, float], Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cache_path = cache_path
        self.contact_email = contact_email
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.offline = offline
        self._opener = opener or (lambda req, timeout: urllib.request.urlopen(req, timeout=timeout))
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}
        self._cache: dict[str, Any] = (read_json(cache_path, default=None) or {}) if cache_path else {}
        self.network_calls = 0

    @property
    def user_agent(self) -> str:
        suffix = f" (mailto:{self.contact_email})" if self.contact_email else ""
        return f"research-gap-radar/0.1{suffix}"

    def get_text(self, url: str) -> str | None:
        """GET with cache. Returns None for 404; raises HttpError once retries are exhausted."""
        if url in self._cache:
            cached = self._cache[url]
            return None if cached == _MISS else cached
        if self.offline:
            raise OfflineMiss(f"offline: no cached response for {url}")

        host = urllib.parse.urlparse(url).netloc
        for attempt in range(self.max_retries + 1):
            self._throttle(host)
            request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                self.network_calls += 1
                with self._opener(request, 30) as response:
                    text = response.read().decode("utf-8", errors="replace")
                self._store(url, text)
                return text
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    self._store(url, _MISS)
                    return None
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    self._sleep(self._retry_delay(exc, attempt))
                    continue
                raise HttpError(f"HTTP {exc.code} for {url}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < self.max_retries:
                    self._sleep(2.0 * (attempt + 1))
                    continue
                raise HttpError(f"Network error for {url}: {exc}") from exc
        raise HttpError(f"Gave up on {url}")  # pragma: no cover

    def get_json(self, url: str) -> Any | None:
        text = self.get_text(url)
        if text is None:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise HttpError(f"Invalid JSON from {url}") from exc

    def _throttle(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            wait = self.min_interval - (self._clock() - last)
            if wait > 0:
                self._sleep(wait)
        self._last_request[host] = self._clock()

    @staticmethod
    def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
        if retry_after and retry_after.isdigit():
            return min(float(retry_after), 60.0)
        return min(5.0 * 2**attempt, 60.0)

    def _store(self, url: str, value: Any) -> None:
        self._cache[url] = value
        if self.cache_path:
            write_json(self.cache_path, self._cache)


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def _q(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def crossref_by_doi(http: HttpClient, doi: str) -> dict[str, Any] | None:
    data = http.get_json(f"https://api.crossref.org/works/{_q(doi)}")
    return (data or {}).get("message")


def crossref_search(http: HttpClient, query: str, *, title: str | None = None) -> dict[str, Any] | None:
    """Best Crossref hit whose title matches `title` (when given) above the threshold."""
    data = http.get_json(
        f"https://api.crossref.org/works?rows=3&select=DOI,title,author,container-title,"
        f"volume,issue,page,issued,type&query.bibliographic={_q(query[:300])}"
    )
    items = ((data or {}).get("message") or {}).get("items") or []
    best, best_score = None, 0.0
    for item in items:
        candidate = (item.get("title") or [""])[0]
        score = title_similarity(candidate, title) if title else 1.0
        if score > best_score:
            best, best_score = item, score
    return best if best is not None and best_score >= TITLE_MATCH_THRESHOLD else None


def _abstract_from_inverted(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    positions: dict[int, str] = {}
    for word, spots in index.items():
        for spot in spots:
            positions[spot] = word
    return " ".join(positions[i] for i in sorted(positions))


def openalex_work(http: HttpClient, *, doi: str | None, title: str | None) -> dict[str, Any] | None:
    """OpenAlex work by DOI, else by title search (title similarity must pass the threshold)."""
    if doi:
        work = http.get_json(f"https://api.openalex.org/works/doi:{_q(doi)}")
        if work:
            return work
    if title:
        data = http.get_json(f"https://api.openalex.org/works?search={_q(title)}&per-page=3")
        for work in (data or {}).get("results") or []:
            if title_similarity(work.get("title") or "", title) >= TITLE_MATCH_THRESHOLD:
                return work
    return None


def openalex_abstract(work: dict[str, Any] | None) -> str:
    return _abstract_from_inverted((work or {}).get("abstract_inverted_index"))


def semantic_scholar_abstract(http: HttpClient, title: str) -> tuple[str, dict[str, Any]] | None:
    data = http.get_json(
        "https://api.semanticscholar.org/graph/v1/paper/search?limit=3&fields=title,abstract,"
        f"externalIds,year&query={_q(title)}"
    )
    for paper in (data or {}).get("data") or []:
        if paper.get("abstract") and title_similarity(paper.get("title") or "", title) >= TITLE_MATCH_THRESHOLD:
            return paper["abstract"], paper
    return None


_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def arxiv_abstract(http: HttpClient, *, arxiv_id: str | None, title: str | None) -> tuple[str, str, str] | None:
    """(abstract, arxiv_id, title) from the arXiv API, by id or by (verified) title search."""
    if arxiv_id:
        url = f"https://export.arxiv.org/api/query?id_list={_q(arxiv_id)}"
    elif title:
        url = f'https://export.arxiv.org/api/query?max_results=3&search_query=ti:{_q(chr(34) + title + chr(34))}'
    else:
        return None
    xml_text = http.get_text(url)
    if not xml_text:
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for entry in root.findall("a:entry", _ATOM):
        entry_title = " ".join((entry.findtext("a:title", "", _ATOM) or "").split())
        summary = " ".join((entry.findtext("a:summary", "", _ATOM) or "").split())
        entry_id = (entry.findtext("a:id", "", _ATOM) or "").rsplit("/abs/", 1)[-1]
        entry_id = re.sub(r"v\d+$", "", entry_id)
        if not summary:
            continue
        if arxiv_id or (title and title_similarity(entry_title, title) >= TITLE_MATCH_THRESHOLD):
            return summary, entry_id, entry_title
    return None
