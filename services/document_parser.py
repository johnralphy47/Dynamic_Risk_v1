import re

from bs4 import BeautifulSoup

from models.exceptions import ParsingError

_DISCARD_TAGS = {"script", "style", "nav", "footer", "header", "noscript", "iframe"}


def parse_html(html: str) -> str:
    try:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(_DISCARD_TAGS):
            tag.decompose()
        return soup.get_text(separator="\n")
    except Exception as exc:
        raise ParsingError(f"HTML parsing failed: {exc}") from exc


def clean_text(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    lines = []
    seen: set = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) < 4:
            continue
        if re.fullmatch(r"[\d\s\-–—|•·]+", stripped):
            normalized = stripped.replace(" ", "")
            if re.fullmatch(r"\d{2,4}[\-–—]\d{2,4}", normalized):
                lines.append(stripped)
                continue
            continue
        if stripped in seen:
            continue
        seen.add(stripped)
        lines.append(stripped)
    return "\n".join(lines)
