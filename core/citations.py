"""Evidence carried from the knowledge tool into a single answer."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite
import re
import unicodedata

REFERENCE = re.compile(r"\[([+-]?[0-9]+)\]")
VERBATIM_MIN = 12
FRAGMENT_MIN_LENGTH = 4
FRAGMENT_START = "，；、："
_MATCH_PUNCTUATION = str.maketrans(
    "", "", unicodedata.normalize("NFKC", "，。、；：！？（）「」『』“”‘’《》…—·-.,;:!?()[]\"'`~")
)
_QUOTE_WITH_REF = re.compile(r"(?:「(?P<corner>[^」]+)」|“(?P<curly>[^“”]{1,200}?)”)\s*\[[0-9]+\]")
_QUOTE = r"(?:「[^」]*」|“[^”]{0,200}?”)"
_QUOTE_LABEL = r"(?:教材原文|原文摘录|原文)[ \t]*[：:]"
_QUOTE_INTRO = rf"(?:[，,；;]?[ \t]*(?:{_QUOTE_LABEL}|(?:教材摘录|引文)[ \t]*[：:]))?"
# An unquoted excerpt stays on the same line and stops at a sentence boundary,
# unless its terminal punctuation is directly followed by the reference.
_UNQUOTED = (
    rf"(?:(?!{_QUOTE_LABEL})(?:[^\r\n\[\]。！？!?.]|\.(?![ \t])"
    rf"|[。！？!?.](?=[ \t]*{REFERENCE.pattern}))){{1,200}}?"
)
_QUOTE_MARKUP = re.compile(
    rf"{_QUOTE_INTRO}[ \t]*(?P<quotes>{_QUOTE}(?:\s*{_QUOTE})*)"
    rf"\s*(?P<quoted_ref>{REFERENCE.pattern})"
    rf"|[，,；;]?[ \t]*{_QUOTE_LABEL}[ \t]*(?P<unquoted>{_UNQUOTED})[ \t]*(?P<unquoted_ref>{REFERENCE.pattern})"
    rf"|{_QUOTE_LABEL}[ \t]*|(?P<bare_ref>{REFERENCE.pattern})"
)
ABSTAIN_TEXT = "教材未覆盖这方面内容。你可以换个问法，或补充想了解的动作、饮食场景和具体条件。"
_SENTENCE_END = re.compile(
    rf"(?:[。！？!?]|\.(?=[ \t]|{REFERENCE.pattern}))[ \t]*(?:{REFERENCE.pattern}[ \t]*)*|\n+"
)
_CITATION_AT_END = re.compile(r"\[[0-9]+\][ \t。！？!?\.\*]*$")
_FREEFORM_SOURCE = re.compile(r"https?://|www\.|《[^》]+》|\]\(", re.IGNORECASE)
_MISSING_COVERAGE = re.compile(
    r"教材未覆盖这方面内容|(?:教材|资料|片段)(?:中|里|中均|里均)?"
    r"(?:没有|未)(?:覆盖|提到|提及|收录|记载|给出|找到|查到)"
)
CITATION_INSTRUCTION = (
    "直接回答用户所问的对象。每个有教材依据的结论独立成句，以 [n] 结尾，句号放在引文之前。"
    "例如：结论。教材原文：「逐字摘录」[n]\n多个引用各自写一对「逐字摘录」[n]，最后一个 [n] 后面不要加句号。"
    "摘录必须从服务端编号资料对应的 excerpt 逐字复制，至少 12 个字，不改写、不拼接、不跨段。"
    "每个 [n] 前必须有且只有一段紧邻的「」引文。"
    "只输出有出处的结论，省略标题、开场、额外背景和无出处的适用范围说明。"
    "如果教材未覆盖用户所问的对象，只输出：教材未覆盖这方面内容。"
    "只使用本轮服务端提供的编号，不复制摘录的脚注编号，不自行创造编号、书名、论文、链接或机构名。"
    "每个句子必须以实质内容开头，不得以「，」「；」「、」「：」开头。"
    "每个句子的正文必须承载完整命题并以句号结尾，不得以冒号、逗号或分号结尾。"
)


def normalize_for_match(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(normalized.split()).translate(_MATCH_PUNCTUATION)


def numbered_evidence(sources: list["RetrievedSource"], start: int = 1) -> list[dict[str, str]]:
    return [
        {"citation": f"[{index}]", "excerpt": source.excerpt}
        for index, source in enumerate(sources, start)
    ]


def offset_references(text: str, count: int, offset: int) -> str:
    mapping = {str(index): f"[{index + offset}]" for index in range(1, count + 1)}
    return REFERENCE.sub(lambda match: mapping.get(match[1], match[0]), text)


@dataclass(frozen=True)
class Citation:
    index: int
    quote: str
    verified: bool


@dataclass(frozen=True)
class SentenceVerdict:
    text: str
    citations: tuple[Citation, ...]
    dropped: tuple[int, ...]

    @property
    def verified(self) -> bool:
        return bool(self.citations)


@dataclass(frozen=True)
class CitationCheck:
    text: str
    cited: int
    out_of_range: int
    unsupported: bool
    omitted: int = 0  # Number of synthesis sentences.
    sentences: tuple[SentenceVerdict, ...] = ()
    verbatim_passed: int = 0
    verbatim_total: int = 0
    verbatim_failed: tuple[str, ...] = ()
    sourced: tuple[str, ...] = ()
    synthesis: tuple[str, ...] = ()
    dropped_fragments: int = 0
    dropped_fragment_samples: tuple[str, ...] = ()


def verifiable_coverage(sourced_count: int, synthesis_count: int) -> float:
    total = sourced_count + synthesis_count
    return round(sourced_count / total, 4) if total else 0.0


def _split_sentences(text: str) -> Iterator[str]:
    start = 0
    for end in _SENTENCE_END.finditer(text):
        # Keep trailing references with the sentence, without moving its punctuation.
        yield text[start:end.end()]
        start = end.end()
    yield text[start:]


def _has_text(sentence: str) -> bool:
    return bool(re.search(r"\w", REFERENCE.sub("", sentence)))


def _is_fragment(sentence: str) -> bool:
    """Identify nearly empty text and lines starting with a dangling separator."""
    body = REFERENCE.sub("", sentence).strip()
    if len(body) < FRAGMENT_MIN_LENGTH:
        return True
    return body[0] in FRAGMENT_START


def _filter_sentence_fragments(text: str, *, require_evidence: bool) -> tuple[list[str], list[str]]:
    retained = []
    dropped = []
    for sentence in _split_sentences(text):
        # Drop format noise without a proposition. Complete claims with no evidence
        # remain in synthesis, and uncited prose outside the evidence path passes through.
        if (REFERENCE.search(sentence) or (require_evidence and _has_text(sentence))) and _is_fragment(sentence):
            dropped.append(sentence)
        else:
            retained.append(sentence)
    return retained, dropped


def _is_refusal(text: str, verified: bool) -> bool:
    """A sentence that says the material doesn't cover this, and carries no evidence."""
    return not verified and bool(_MISSING_COVERAGE.search(text))


def _layer_sentences(
    clean: str, statements: list[tuple[str, bool]], *, require_evidence: bool,
    cited: int, out_of_range: int, **stats,
) -> CitationCheck:
    unsupported = (
        require_evidence
        and not any(verified for _, verified in statements)
        and all(_is_refusal(text, verified) for text, verified in statements)
    )
    if unsupported:
        return CitationCheck("", 0, out_of_range, True, **stats)
    sourced = tuple(sentence for sentence, verified in statements if verified)
    synthesis = tuple(sentence for sentence, verified in statements if not verified)
    if require_evidence:
        clean = "\n".join(sentence for sentence, _ in statements)
        cited = len(REFERENCE.findall(clean))
    return CitationCheck(
        clean, cited, out_of_range, False, omitted=len(synthesis),
        sourced=sourced, synthesis=synthesis, **stats,
    )


def check_citations(
    text: str, source_count: int, *, require_evidence: bool,
    sources: list["RetrievedSource"] | None = None,
) -> CitationCheck:
    if sources is not None:
        return _check_verbatim(text, sources, require_evidence=require_evidence)
    indices = {str(index) for index in range(1, source_count + 1)}
    cited = 0
    out_of_range = sum(match[1] not in indices for match in REFERENCE.finditer(text))

    def strip_unknown(match: re.Match) -> str:
        nonlocal cited
        if match[1] in indices:
            cited += 1
            return match[0]
        return ""

    cleaned_fragments = []
    statements = []
    retained, dropped = _filter_sentence_fragments(text, require_evidence=require_evidence)
    for fragment in retained:
        sentence = REFERENCE.sub(strip_unknown, fragment)
        cleaned_fragments.append(sentence)
        if _has_text(sentence):
            sourced = bool(_CITATION_AT_END.search(sentence.strip())) and not _FREEFORM_SOURCE.search(sentence)
            visible = sentence if sourced else REFERENCE.sub("", sentence)
            statements.append((visible.strip(), sourced))
    return _layer_sentences(
        "".join(cleaned_fragments).strip(), statements,
        require_evidence=require_evidence, cited=cited, out_of_range=out_of_range,
        dropped_fragments=len(dropped),
        dropped_fragment_samples=tuple(sentence.strip()[:40] for sentence in dropped[:3]),
    )


def _check_verbatim(
    text: str, sources: list["RetrievedSource"], *, require_evidence: bool,
) -> CitationCheck:
    excerpts = [normalize_for_match(source.excerpt) for source in sources]
    attempts: list[Citation] = []
    original_citations: list[str] = []
    failure_by_attempt: dict[int, str] = {}
    out_of_range = 0

    def record(match: re.Match) -> str:
        nonlocal out_of_range
        ref = match["quoted_ref"] or match["unquoted_ref"] or match["bare_ref"]
        if ref is None:
            return ""  # A label without a citation leaves its text visible.
        index = int(ref[1:-1])
        in_range = 1 <= index <= len(excerpts)
        out_of_range += not in_range
        quoted = match["quotes"]
        unquoted = match["unquoted"]
        pair = _QUOTE_WITH_REF.fullmatch(quoted + ref) if quoted else None
        quote = (pair["corner"] or pair["curly"]) if pair else ""
        if unquoted is not None and ref[1:-1].isdigit():
            quote = unquoted
        normalized = normalize_for_match(quote)
        verified = (
            in_range and "「" not in quote and len(normalized) >= VERBATIM_MIN
            and normalized in excerpts[index - 1]
        )
        attempts.append(Citation(index, quote, verified))
        original_citations.append(match[0])
        if not verified:
            original_quote = unquoted if unquoted is not None else (quoted[1:-1] if quoted else "")
            sample = original_quote[:60] if original_quote.strip() else "<无引文>"
            failure_by_attempt[len(attempts)] = f"{ref} {sample}"
        return f"[{len(attempts)}]"

    # Temporary reference numbers keep failed attempts attached to their own sentences.
    marked = _QUOTE_MARKUP.sub(record, text)
    retained, dropped = _filter_sentence_fragments(marked, require_evidence=require_evidence)

    def candidate(match: re.Match) -> Citation:
        return attempts[int(match[1]) - 1]

    def visible_reference(match: re.Match) -> str:
        citation = candidate(match)
        return f"[{citation.index}]" if citation.verified else ""

    sentences = []
    statements = []
    kept_attempts = []
    for sentence in retained:
        indices = [int(match[1]) for match in REFERENCE.finditer(sentence)]
        kept_attempts.extend(indices)
        refs = [attempts[index - 1] for index in indices]
        has_text = _has_text(sentence)
        if not has_text and not refs:
            continue
        visible = REFERENCE.sub(visible_reference, sentence).strip()
        verdict = SentenceVerdict(
            visible, tuple(ref for ref in refs if ref.verified), tuple(ref.index for ref in refs if not ref.verified)
        )
        sentences.append(verdict)
        if has_text:
            statements.append((visible, verdict.verified))

    clean = REFERENCE.sub(visible_reference, "".join(retained)).strip()
    failed_samples = [failure_by_attempt[index] for index in kept_attempts if index in failure_by_attempt]
    dropped_samples = tuple(
        REFERENCE.sub(lambda match: original_citations[int(match[1]) - 1], sentence).strip()[:40]
        for sentence in dropped[:3]
    )
    return _layer_sentences(
        clean, statements, require_evidence=require_evidence,
        cited=len(REFERENCE.findall(clean)), out_of_range=out_of_range,
        sentences=tuple(sentences), verbatim_passed=sum(attempts[index - 1].verified for index in kept_attempts),
        verbatim_total=len(kept_attempts), verbatim_failed=tuple(failed_samples[:3]),
        dropped_fragments=len(dropped), dropped_fragment_samples=dropped_samples,
    )


@dataclass(frozen=True)
class RetrievedSource:
    doc_title: str
    heading_path: str
    parent_id: str
    score: float
    excerpt: str

    @classmethod
    def from_document(cls, doc: dict) -> "RetrievedSource | None":
        excerpt = str(doc.get("content") or "").strip()[:1200]
        parent_id = str(doc.get("parent_id") or doc.get("document_id") or "").strip()
        title = str(doc.get("title") or "").strip()
        if not (excerpt and parent_id and title):
            return None
        # The original retrieval score is available regardless of the rerank provider.
        score = doc.get("score")
        return cls(
            doc_title=title,
            heading_path=str(doc.get("heading_path") or "").strip(),
            parent_id=parent_id,
            score=float(score) if isinstance(score, (int, float)) and isfinite(score) else 0.0,
            excerpt=excerpt,
        )
