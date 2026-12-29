"""
Assemble what the model sees for one document:
- numbered segments
- the document's KB
- the claim templates
- some metadata

The context is built deterministically from the domain objects, so the same inputs always give 
the same rendered text and thus the same LLM request (and cache key).

For long documents:
If a TokenCounter and a budget are given, segments are dropped according to a SegmentSelector 
until the rendered context fits. Only the segments are cut, never the KB or the templates, and 
the kept segments stay in document order.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from crux.domain.base import Frozen, NonEmptyStr
from crux.domain.document import ChildAsset, Document, Modality, TextChildAsset
from crux.domain.ids import ChildUID, RootUID, SegmentID
from crux.domain.kb import DocumentKB, KBEntry
from crux.domain.topic import ClaimTemplate
from crux.ingestion.issues import IngestionIssue
from crux.llm.base import Message, TokenCounter
from datetime import date
from pydantic import Field, model_validator
from typing import Protocol


SOURCE = "cfe.context"

# Asset aliases shown to the model: T1, T2, ... for text assets and I1, I2, ... for image assets,
# numbered in document order. They are short and stable (unlike child_uids), and independent of 
# which modalities are enabled, so an evidence reference such as "T1:segment-3" means the same 
# thing in every run.
_ALIAS_PREFIX: Mapping[Modality, str] = {
    Modality.TEXT: "T",
    Modality.IMAGE: "I",
    Modality.AUDIO: "A",
    Modality.VIDEO: "V",
}

# The tags that delimit the parts of the rendered context. Document text that happens to contain
# one of them is neutralized (see _neutralize) so it cannot close a block early (prompt injection).
_TAG_PATTERN = re.compile(r"<(/?)(document|kb|templates)\b", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")


###############################################################################
#                                 Data model                                  #
###############################################################################

class ContextSegment(Frozen):
    """
    One unit of document content shown to the model, e.g., a text segment.

    Attributes:
        ref: Reference used in the prompt and in evidence, e.g. "T1:segment-3".
        child_uid: The child asset the segment comes from.
        seg_id: The segment ID inside that asset (for images, the asset alias itself).
        text: The segment text as shown to the model (newlines collapsed to spaces).
    """
    ref: NonEmptyStr
    child_uid: ChildUID
    seg_id: SegmentID
    text: str


class DocumentContext(Frozen):
    """
    Everything the extractor needs to know about one document.

    Attributes:
        root_uid: The document ID, i.e. parent_uid.
        language: Document language (None if unknown or mixed).
        content_date: Publication date, if known (helps the model resolve claim datetimes).
        source_url: URL of the document, if known (helps the model identify the claim medium).
        segments: The segments shown to the model, in document order.
        kb: The document's KB entries, in KB order.
        templates: The claim templates the model may choose from, sorted by topic and template ID.
        total_segments: Number of segments before any were dropped for the token budget.
        skipped_assets: Child UIDs of assets that were not rendered (e.g. images in a text-only run).
        token_count: Token count of render_context(self), if a TokenCounter was used.
    """
    root_uid: RootUID
    language: str | None = None
    content_date: date | None = None
    source_url: str | None = None
    segments: tuple[ContextSegment, ...] = Field(min_length=1)
    kb: tuple[KBEntry, ...] = Field(min_length=1)
    templates: tuple[ClaimTemplate, ...] = Field(min_length=1)
    total_segments: int = Field(ge=1)
    skipped_assets: tuple[ChildUID, ...] = Field(default_factory=tuple)
    token_count: int | None = Field(default=None, ge=0)
    
    @model_validator(mode="after")
    def _check(self) -> DocumentContext:
        refs = [s.ref for s in self.segments]
        if len(refs) != len(set(refs)):
            raise ValueError(f"{self.root_uid}: duplicate segment references")
        ent_ids = [e.ent_id for e in self.kb]
        if len(ent_ids) != len(set(ent_ids)):
            raise ValueError(f"{self.root_uid}: duplicate ent_id")
        if any(e.root_uid != self.root_uid for e in self.kb):
            raise ValueError(f"{self.root_uid}: KB entries must belong to this document")
        template_ids = [t.template_id for t in self.templates]
        if len(template_ids) != len(set(template_ids)):
            raise ValueError(f"{self.root_uid}: duplicate template_id")
        if self.total_segments < len(self.segments):
            raise ValueError(f"{self.root_uid}: total_segments must be >= len(segments)")
        return self

    @property
    def dropped_segments(self) -> int:
        return self.total_segments - len(self.segments)

    def segment(self, ref: str) -> ContextSegment | None:
        return next((s for s in self.segments if s.ref == ref), None)

    def kb_entry(self, ent_id: str) -> KBEntry | None:
        return next((e for e in self.kb if e.ent_id == ent_id), None)

    def template(self, template_id: str) -> ClaimTemplate | None:
        return next((t for t in self.templates if t.template_id == template_id), None)

    @property
    def author_entry(self) -> KBEntry | None:
        return next((e for e in self.kb if e.is_author), None)


###############################################################################
#                               Asset renderers                               #
###############################################################################

class AssetRenderer(Protocol):
    """
    Protocol for asset renderers. Turns a child asset into segments that the model can read.
    """
    def render(self, asset: ChildAsset, alias: str) -> list[ContextSegment]: ...


class TextAssetRenderer:
    """
    Renders a text asset as its LTF segments, one line each. Empty segments are skipped.
    """
    def render(self, asset: ChildAsset, alias: str) -> list[ContextSegment]:
        if not isinstance(asset, TextChildAsset):
            raise TypeError(f"TextAssetRenderer cannot render {type(asset).__name__}")
        segments = []
        for seg in asset.segments:
            text = _WHITESPACE.sub(" ", asset.segment_text(seg)).strip()
            if text:
                segments.append(ContextSegment(ref=f"{alias}:{seg.seg_id}", child_uid=asset.child_uid, seg_id=seg.seg_id, text=text))
        return segments


DEFAULT_RENDERERS: Mapping[Modality, AssetRenderer] = {Modality.TEXT: TextAssetRenderer()}


def asset_aliases(document: Document) -> dict[ChildUID, str]:
    """
    Aliases (T1, I1, ...) for all child assets, numbered per modality in document order.

    Args:
        document: The document to generate aliases for.

    Returns:
        A dictionary mapping child UIDs to their aliases.
    """
    counters: dict[Modality, int] = {}
    aliases: dict[ChildUID, str] = {}
    for asset in document.child_assets:
        n = counters.get(asset.modality, 0) + 1
        counters[asset.modality] = n
        aliases[asset.child_uid] = f"{_ALIAS_PREFIX[asset.modality]}{n}"
    return aliases


###############################################################################
#                              Segment selection                              #
###############################################################################

class SegmentSelector(Protocol):
    """
    Protocol for segment selectors. Ranks segments by importance for a document that exceeds the token budget.
    The context keeps the longest prefix of the ranking that fits, then restores document order.
    """
    def priority(self, segments: Sequence[ContextSegment]) -> list[int]: ...


class HeadTailSelector:
    """
    Keeps the first `head` and the last `tail` segments first: 
    The headline, the lead and the closing paragraphs are where claimers and the author's stance most often appear.
    The remaining segments follow in document order.

    A retrieval-based selector that also ranks the middle by relevance to the templates can replace this one
    without changing the context code. It takes the claim templates in its constructor.
    """
    def __init__(self, head: int = 3, tail: int = 2):
        if head < 0 or tail < 0:
            raise ValueError("Head and tail must be non-negative integers.")
        self.head = head
        self.tail = tail

    def priority(self, segments: Sequence[ContextSegment]) -> list[int]:
        n = len(segments)
        first = list(range(min(self.head, n)))
        last = [i for i in range(max(n - self.tail, 0), n) if i not in first]
        rest = [i for i in range(n) if i not in first and i not in last]
        return first + last + rest


###############################################################################
#                                  Rendering                                  #
###############################################################################

def _neutralize(text: str) -> str:
    """
    Replace '<' in anything that looks like one of our block tags with a full-width '＜'.
    
    This prevents prompt injection by ensuring that document text containing our block tags
    cannot accidentally close a block early.
    """
    return _TAG_PATTERN.sub(lambda m: f"＜{m.group(1)}{m.group(2)}", text)


def _one_line(text: str) -> str:
    """
    Replace all whitespace with a single space and strip the result.
    """
    return _neutralize(_WHITESPACE.sub(" ", text).strip())


def render_context(ctx: DocumentContext) -> str:
    """
    The canonical text form of a context: document segments, KB table and template cards, each 
    in its own delimited block.
    
    prompting.py embeds this text; the token budget is measured on it.
    """
    meta = [f'root_uid="{ctx.root_uid}"', f'language="{ctx.language or "unknown"}"']
    
    if ctx.content_date is not None:
        meta.append(f'date="{ctx.content_date.isoformat()}"')
    
    if ctx.source_url:
        meta.append(f'source="{_one_line(ctx.source_url)}"')

    lines = [f"<document {' '.join(meta)}>"]
    lines += [f"[{s.ref}] {_neutralize(s.text)}" for s in ctx.segments]
    if ctx.dropped_segments:
        lines.append(f"[... {ctx.dropped_segments} of {ctx.total_segments} segments omitted for length ...]")
    lines.append("</document>")
    lines.append("")

    lines.append("<kb>")
    lines += [f"{e.ent_id} | {_one_line(e.entity_mention)}" for e in ctx.kb]
    lines.append("</kb>")
    lines.append("")

    lines.append("<templates>")
    topic = None
    for t in ctx.templates:
        if t.topic != topic:
            topic = t.topic
            lines.append(f"Topic: {_one_line(t.topic)}")
        hint = f" | X type: {t.x_hint}" if t.x_hint else ""
        lines.append(f"  {t.template_id} | Subtopic: {_one_line(t.subtopic)} | Template: {_one_line(t.template_text)}{hint}")
    lines.append("</templates>")
    return "\n".join(lines)


###############################################################################
#                                   Builder                                   #
###############################################################################

def _sorted_templates(templates: Iterable[ClaimTemplate]) -> tuple[ClaimTemplate, ...]:
    """
    Group claim templates by topic, then by claim ID.
    """
    return tuple(sorted(templates, key=lambda t: (t.topic, t.template_id)))


def build_context(
    document: Document,
    kb: DocumentKB | None,
    templates: Iterable[ClaimTemplate],
    *,
    renderers: Mapping[Modality, AssetRenderer] = DEFAULT_RENDERERS,
    token_counter: TokenCounter | None = None,
    max_tokens: int | None = None,
    selector: SegmentSelector | None = None,
) -> tuple[DocumentContext | None, list[IngestionIssue]]:
    """
    Build the context for a single document.

    Args:
        document: The document.
        kb: The document's KB (read with ensure_author=True).
        templates: The claim templates of the run (all target topics).
        renderers: One renderer per enabled modality; assets of other modalities are skipped.
        token_counter: Counts tokens of the rendered context. Without it, no budget is enforced.
        max_tokens: Token budget for the rendered context.
        selector: Ranks segments when the budget is exceeded (default: HeadTailSelector()).
    
    Returns:
        The context, or None if the document cannot be processed, and the issues found.
    """
    issues: list[IngestionIssue] = []
    root_uid = document.root_uid

    if kb is None or not kb.entries:
        issues.append(IngestionIssue.error(SOURCE, root_uid, "document has no KB or an empty KB; skipped"))
        return None, issues
    
    if kb.root_uid != root_uid:
        issues.append(IngestionIssue.error(SOURCE, root_uid, f"KB belongs to document {kb.root_uid}, not the current document ({root_uid}); skipped"))
        return None, issues

    if not any(e.is_author for e in kb.entries):
        issues.append(IngestionIssue.warning(SOURCE, root_uid, "KB has no author entry; read KBs with ensure_author=True"))

    sorted_templates = _sorted_templates(templates)
    if not sorted_templates:
        issues.append(IngestionIssue.error(SOURCE, root_uid, "no claim templates provided; skipped"))
        return None, issues

    aliases = asset_aliases(document)
    segments: list[ContextSegment] = []
    skipped: list[ChildUID] = []
    for asset in document.child_assets:
        renderer = renderers.get(asset.modality)
        if renderer is None:
            skipped.append(asset.child_uid)
            continue
        segments.extend(renderer.render(asset, aliases[asset.child_uid]))

    if not segments:
        issues.append(IngestionIssue.warning(SOURCE, root_uid, "document has no usable text; skipped (0 claim frames)"))
        return None, issues
    
    def make(selected_segments: Sequence[ContextSegment], token_count: int | None = None) -> DocumentContext:
        """
        Create a DocumentContext from selected segments.
        
        Args:
            selected_segments: The selected segments to include in the context.
            token_count: The token count of the context.
        
        Returns:
            The DocumentContext.
        """
        return DocumentContext(
            root_uid=root_uid,
            language=document.language,
            content_date=document.content_date,
            source_url=document.source_url,
            segments=tuple(selected_segments),
            kb=kb.entries,
            templates=sorted_templates,
            total_segments=len(segments),
            skipped_assets=tuple(skipped),
            token_count=token_count,
        )

    if token_counter is None or max_tokens is None:
        return make(segments), issues

    # Count tokens of a DocumentContext.
    def count_ctx_tokens(ctx: DocumentContext) -> int:
        return token_counter.count_tokens([Message.user(render_context(ctx))])

    full_ctx = make(segments)
    full_count = count_ctx_tokens(full_ctx)
    if full_count <= max_tokens:
        return full_ctx.model_copy(update={"token_count": full_count}), issues

    # Keep the longest prefix of the priority ranking that fits the token budget.
    # Binary search, the count grows with the number of selected segments.
    ordered_doc_seg_ids = (selector or HeadTailSelector()).priority(segments)
    if sorted(ordered_doc_seg_ids) != list(range(len(segments))):
        raise ValueError("SegmentSelector.priority must return a permutation of the segment indices")

    best: tuple[DocumentContext, int] | None = None
    lo, hi = 1, len(segments) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        ctx = make([segments[i] for i in sorted(ordered_doc_seg_ids[:mid])])
        n = count_ctx_tokens(ctx)
        if n <= max_tokens:
            best = (ctx, n)
            lo = mid + 1
        else:
            hi = mid - 1

    if best is None:
        issues.append(IngestionIssue.error(
            SOURCE, root_uid, f"context does not fit into {max_tokens} tokens even with one segment (KB and templates too long); skipped"
        ))
        return None, issues

    ctx, n = best
    issues.append(IngestionIssue.warning(
        SOURCE, root_uid, f"{full_count} tokens > budget {max_tokens}: kept {len(ctx.segments)} of {len(segments)} segments"
    ))
    return ctx.model_copy(update={"token_count": n}), issues
