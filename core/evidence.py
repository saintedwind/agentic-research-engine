"""Source normalization, citation validation and safe report rendering."""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

MAX_EVIDENCE = 16
MAX_EXCERPT = 700


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def canonical_url(value: Any) -> str:
    if not isinstance(value, str) or len(value) > 2048:
        return ""
    value = value.strip()
    if re.search(r"[\x00-\x20\x7f\\]", value):
        return ""
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
            return ""
        host = parsed.hostname.lower()
        host = f"[{host}]" if ":" in host else host
        port = parsed.port
        default_port = 443 if parsed.scheme == "https" else 80
        authority = f"{host}:{port}" if port is not None and port != default_port else host
    except ValueError:
        return ""
    return urlunsplit((parsed.scheme, authority, parsed.path or "/", parsed.query, ""))


def collect_evidence(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: dict[str, dict[str, Any]] = {}
    checked = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for block in blocks:
        for result in block.get("results", []):
            url = canonical_url(result.get("url"))
            content = result.get("content")
            if not url or not isinstance(content, str) or not normalize_text(content):
                continue
            excerpt = normalize_text(content)[:MAX_EXCERPT]
            title = result.get("title")
            source_id = "S" + hashlib.sha256(url.encode()).hexdigest()[:10]
            score = result.get("score")
            score = float(score) if isinstance(score, (int, float)) and math.isfinite(score) else 0.0
            source = {
                "id": source_id,
                "url": url,
                "original_url": result["url"].strip(),
                "title": title.strip()[:300] if isinstance(title, str) and title.strip() else url,
                "excerpt": excerpt,
                "score": score,
                "retrieved_at": result.get("retrieved_at") or checked,
                "origin": result.get("origin") or "tavily_search_excerpt",
            }
            if url not in sources or (score, len(excerpt)) > (
                sources[url]["score"], len(sources[url]["excerpt"])
            ):
                sources[url] = source
    return sorted(sources.values(), key=lambda source: (-source["score"], source["id"]))[:MAX_EVIDENCE]


def check_citations(claims: list[dict], evidence: list[dict]) -> list[str]:
    by_id = {source["id"]: source for source in evidence}
    errors = []
    for number, claim in enumerate(claims, 1):
        if claim["text"].rstrip().endswith(("?", "؟")):
            errors.append(f"Claim {number} is phrased as a question.")
        citations = claim.get("citations")
        if not isinstance(citations, list) or not citations:
            errors.append(f"Claim {number} has no citations.")
            continue
        for citation in citations:
            if not isinstance(citation, dict):
                errors.append(f"Claim {number} has a malformed citation.")
                continue
            key = citation.get("source_id")
            source = by_id.get(key) if isinstance(key, str) else None
            quote_text = citation.get("quote")
            excerpt = normalize_text(quote_text) if isinstance(quote_text, str) else ""
            if not source:
                errors.append(f"Claim {number} cites an unavailable source.")
            elif not excerpt:
                errors.append(f"Claim {number} has an empty quotation.")
            elif excerpt not in source["excerpt"]:
                errors.append(f"Claim {number} quotes text that is absent from the cited excerpt.")
    return list(dict.fromkeys(errors))


def markdown_text(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>])", r"\\\1", normalize_text(value))


def render_report(state: dict) -> str:
    lines = [f"# {markdown_text(state['topic'])}", "", f"Review status: **{state['review_status']}**", ""]
    evidence = {source["id"]: source for source in state.get("evidence", [])}
    claims = state.get("claims", [])
    if claims and not state.get("citation_errors"):
        lines.extend(["## Findings", ""])
        for index, claim in enumerate(claims, 1):
            lines.extend([f"{index}. {markdown_text(claim['text'])}", ""])
            for citation in claim["citations"]:
                source = evidence[citation["source_id"]]
                link = quote(source["original_url"], safe=":/?&=+;%#@")
                lines.append(f"   - [{source['id']}](<{link}>) · “{markdown_text(citation['quote'])}”")
            lines.append("")
    elif evidence:
        lines.extend(["## Retrieved excerpts", ""])
        for source in evidence.values():
            link = quote(source["original_url"], safe=":/?&=+;%#@")
            lines.extend([f"- [{source['id']}](<{link}>) · {markdown_text(source['excerpt'])}", ""])
    lines.extend(["## Limitations", ""])
    notes = list(state.get("limitations", [])) + list(state.get("citation_errors", []))
    if state.get("critique"):
        notes.append(state["critique"])
    if any(block.get("error") for block in state.get("research", [])):
        notes.append("One or more search requests failed. Source coverage may be incomplete.")
    if notes:
        lines.extend(f"- {markdown_text(note)}" for note in dict.fromkeys(notes))
    lines.append("- Citation checks verify excerpt text and reject questions as findings. Factual support still requires reviewing the cited source.")
    return "\n".join(lines) + "\n"
