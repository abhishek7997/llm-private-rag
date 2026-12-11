import hashlib
import logging
import re
import statistics
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from transformers import AutoTokenizer

from config.chunker import get_settings

logger = logging.getLogger(__name__)

CHUNKER_VERSION = "3"
HEADING_SEPARATOR = " › "

FRONT_MATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*(?:\{\s*#([\w-]+)\s*\})?\s*$")
ADMONITION_RE = re.compile(r"^\s*/{3,}\s*(.*?)\s*$")
CODE_INCLUDE_RE = re.compile(r"^\s*\{\*\s*(\S+)(.*?)\*\}\s*$")
RAW_INCLUDE_RE = re.compile(r"\{!>?\s*(.+?)\s*!\}")
LINE_RANGE_RE = re.compile(r"ln\[(\d+):(\d+)\]")
HTML_RE = re.compile(r"<!--.*?-->|</?[a-zA-Z][^>]*>")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")


@dataclass
class Chunk:
    source_path: str
    heading_path: list[str]
    anchor: str | None
    chunk_index: int
    text: str
    token_count: int = field(init=False)

    def __post_init__(self):
        self.token_count = count_tokens(self.embed_text)

    @property
    def heading(self) -> str:
        return HEADING_SEPARATOR.join(self.heading_path)

    @property
    def embed_text(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading_path else self.text


@lru_cache
def get_tokenizer():
    return AutoTokenizer.from_pretrained(get_settings().EMBEDDING_MODEL)


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text, add_special_tokens=False, verbose=False))


def read_include(raw_path: str, include_base: Path, repo_root: Path) -> list[str]:
    path = (include_base / raw_path).resolve()
    if not path.is_relative_to(repo_root.resolve()) or not path.is_file():
        logger.warning("Missing include: %s", raw_path)
        return []
    return path.read_text(encoding="utf-8").splitlines()


def admonition_label(spec: str) -> str | None:
    kind, _, title = (part.strip() for part in spec.partition("|"))
    if not kind:
        return None
    if kind == "tab":
        return f"{title}:" if title else None
    return f"{kind.capitalize()}: {title}" if title else f"{kind.capitalize()}:"


def clean(text: str, include_base: Path, repo_root: Path) -> list[str]:
    out: list[str] = []
    fence_language = None

    for line in FRONT_MATTER_RE.sub("", text).splitlines():
        if FENCE_RE.match(line):
            fence_language = line.strip().strip("`~").split(" ")[0].lower() if fence_language is None else None
            out.append(line)
        elif fence_language == "console":
            out.append(HTML_RE.sub("", line))
        elif fence_language is not None:
            include = RAW_INCLUDE_RE.search(line)
            out.extend(read_include(include.group(1), include_base, repo_root) if include else [line])
        elif include := CODE_INCLUDE_RE.match(line):
            raw_path, options = include.groups()
            code = read_include(raw_path, include_base, repo_root)
            if line_range := LINE_RANGE_RE.search(options):
                code = code[int(line_range.group(1)) - 1:int(line_range.group(2))]
            if code:
                out.extend([f"```{Path(raw_path).suffix.lstrip('.')}", *code, "```"])
        elif admonition := ADMONITION_RE.match(line):
            if label := admonition_label(admonition.group(1)):
                out.append(label)
        else:
            out.append(HTML_RE.sub("", LINK_RE.sub(r"\1", IMAGE_RE.sub("", line))).rstrip())

    return out


def split_sections(lines: list[str]) -> list[tuple[list[str], str | None, list[str]]]:
    sections: list[tuple[list[str], str | None, list[str]]] = [([], None, [])]
    open_headings: list[tuple[int, str]] = []
    block: list[str] = []
    in_fence = False

    def end_block():
        if block:
            sections[-1][2].append("\n".join(block))
            block.clear()

    for line in lines:
        if FENCE_RE.match(line):
            if not in_fence:
                end_block()
            block.append(line)
            if in_fence:
                end_block()
            in_fence = not in_fence
        elif in_fence:
            block.append(line)
        elif heading := HEADING_RE.match(line):
            end_block()
            level = len(heading.group(1))
            while open_headings and open_headings[-1][0] >= level:
                open_headings.pop()
            open_headings.append((level, heading.group(2)))
            sections.append(([text for _, text in open_headings], heading.group(3), []))
        elif line.strip():
            block.append(line)
        else:
            end_block()
    end_block()

    return [section for section in sections if section[2]]


def pack(pieces: list[str], budget: int, joiner: str) -> list[str]:
    packed: list[str] = []
    current: list[str] = []
    used = 0
    for piece in pieces:
        tokens = count_tokens(piece)
        if current and used + tokens > budget:
            packed.append(joiner.join(current))
            current, used = [], 0
        current.append(piece)
        used += tokens
    if current:
        packed.append(joiner.join(current))
    return packed


def split_lines(lines: list[str], budget: int) -> list[str]:
    pieces: list[str] = []
    for line in lines:
        if count_tokens(line) <= budget:
            pieces.append(line)
        else:
            pieces.extend(line[i:i + budget] for i in range(0, len(line), budget))
    return pack(pieces, budget, "\n")


def split_block(block: str, budget: int) -> list[str]:
    if count_tokens(block) <= budget:
        return [block]
    lines = block.split("\n")
    if not FENCE_RE.match(lines[0]):
        return split_lines(lines, budget)
    opening, *code, closing = lines
    code_budget = budget - count_tokens(f"{opening}\n{closing}")
    return [f"{opening}\n{piece}\n{closing}" for piece in split_lines(code, code_budget)]


def chunk_file(path: Path, docs_dir: Path, repo_root: Path, max_tokens: int) -> tuple[str, list[Chunk]]:
    source_path = path.relative_to(docs_dir).as_posix()
    lines = clean(path.read_text(encoding="utf-8"), docs_dir.parent, repo_root)
    content_hash = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()

    chunks: list[Chunk] = []
    for heading_path, anchor, blocks in split_sections(lines):
        budget = max(max_tokens - count_tokens(HEADING_SEPARATOR.join(heading_path)), max_tokens // 2)
        pieces = [piece for block in blocks for piece in split_block(block, budget)]
        for text in pack(pieces, budget, "\n\n"):
            chunks.append(Chunk(source_path, heading_path, anchor, len(chunks), text))

    return content_hash, chunks


def is_excluded(relative_path: str, exclude: list[str]) -> bool:
    return any(relative_path.startswith(rule) if rule.endswith("/") else relative_path == rule
               for rule in exclude)


def iter_markdown_files(docs_dir: Path, exclude: list[str]):
    for path in sorted(docs_dir.rglob("*.md")):
        if not is_excluded(path.relative_to(docs_dir).as_posix(), exclude):
            yield path


def main():
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(errors="replace")
    settings = get_settings()
    if not settings.docs_dir.is_dir():
        sys.exit(f"Docs folder not found: {settings.docs_dir.resolve()}")

    chunks: list[Chunk] = []
    for path in iter_markdown_files(settings.docs_dir, settings.DOCS_EXCLUDE):
        chunks.extend(chunk_file(path, settings.docs_dir, settings.DOCS_REPO_DIR, settings.CHUNK_MAX_TOKENS)[1])

    tokens = [chunk.token_count for chunk in chunks]
    print(f"Files: {len({chunk.source_path for chunk in chunks})} | Chunks: {len(chunks)}")
    print(f"Tokens: min {min(tokens)}, median {statistics.median(tokens):.0f}, max {max(tokens)}")
    print(f"Over {settings.EMBEDDING_MAX_TOKENS}: {sum(t + 2 > settings.EMBEDDING_MAX_TOKENS for t in tokens)} | "
          f"under 50: {sum(t < 50 for t in tokens)}")
    sample = next(chunk for chunk in chunks if "```" in chunk.text)
    print(f"\n{sample.source_path}#{sample.anchor} | {sample.token_count} tokens\n{sample.embed_text[:600]}")


if __name__ == "__main__":
    main()
