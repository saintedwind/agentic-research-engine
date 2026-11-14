"""Check the bundled snapshots against the official Python PEP pages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.request import Request, urlopen

from core.evidence import normalize_text
from core.replay import load_suite


class PageText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in {"p", "div", "li", "section", "br", "h1", "h2", "h3"}:
            self.parts.append(" ")


def verify(item: tuple[str, dict]) -> tuple[str, bool]:
    pep, source = item
    request = Request(f"https://peps.python.org/pep-{int(pep):04d}/",
                      headers={"User-Agent": "AgenticResearchEngine/source-verification"})
    with urlopen(request, timeout=15) as response:
        page = PageText()
        page.feed(response.read().decode("utf-8"))
    return pep, source["content"] in normalize_text("".join(page.parts))


def main() -> None:
    sources = load_suite()["sources"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(verify, sources.items()))
    for pep, matched in results:
        print(f"PEP {pep}: {'matched' if matched else 'excerpt differs'}")
    if not all(matched for _, matched in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
