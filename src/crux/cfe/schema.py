"""
The draft type the LLM fills in, and the per-document JSON schema that constrains the draft.

ClaimDraft is deliberately loose: it only parses what the model returned.
All domain rules (the template's X type, evidence check, datetime parsing, mapping to KB entries) are applied in validate.py,
the only place where ClaimDraft objects become OutputClaimFrame objects.

The JSON schema, in contrast, is strict and built per document: claim template IDs, KB entity IDs and segment references are enums,
so that structured output (guided decoding) can only produce IDs that exist in this document.
With IdStyle.LABELED the enum values carry the mention text as well ("EntID_9: Salvador Illa");
parse() maps them back to plain IDs, so ClaimDraft always holds plain IDs.
"""

from __future__ import annotations

import re
from crux.domain.claim import EpistemicStatus, SentimentStatus
from crux.llm.base import JsonSchemaFormat
from dataclasses import dataclass, field
from enum import StrEnum
from pydantic import BaseModel, ConfigDict, ValidationError
from typing import Any
from .context import DocumentContext


SCHEMA_NAME = "claim_frames"

MAX_EVIDENCE = 3
MAX_QUOTE_CHARS = 400
MAX_DESCRIPTION_CHARS = 300
MAX_LABEL_CHARS = 80

# LDC claim datetime, e.g. "on 2020-03-xxTxx:xx:xx" (lower-case x for unknown parts).
# Unknown datetimes are null. ClaimDatetime.parse still validates the value in validate.py.
CLAIM_DATETIME_PATTERN = (
    r"^(before|on|after) (\d{4}|xxxx)-(\d{2}|xx)-(\d{2}|xx)T(\d{2}|xx):(\d{2}|xx):(\d{2}|xx)$"
)

_WHITESPACE = re.compile(r"\s+")


class IdStyle(StrEnum):
    """
    How IDs appear as enum values in the schema; an experiment variable.
    """
    PLAIN = "plain"        # e.g., "EntID_9"
    LABELED = "labeled"    # e.g., "EntID_9: Salvador Illa"


class DraftParseError(ValueError):
    """The model output is valid JSON but does not have the shape of a draft list. Short message, no document text."""


###############################################################################
#                                 Draft types                                 #
###############################################################################

class _Loose(BaseModel):
    """
    A loose pydantic model for draft parsing.
    Unknown keys are ignored and values are not checked against the document.
    """
    model_config = ConfigDict(frozen=True, extra="ignore")


class EvidenceDraft(_Loose):
    """
    An evidence draft as proposed by the model.
    
    Attributes:
        segment_id: The ID of the segment where the evidence is found.
        quote: The quote from the segment.
    """
    segment_id: str
    quote: str


class ClaimDraft(_Loose):
    """
    A claim frame as proposed by the model.
    IDs are plain IDs (without entity mention).
    Field order matches the schema: evidence first, so the model finds evidential information before selecting IDs.
    
    Attributes:
        evidence: The evidence drafts as proposed by the model.
        template_id: The ID of the claim template.
        x_ent_id: The ID of the entity that is the subject of the claim.
        claimer_ent_id: The ID of the entity that is the claimer.
        affiliation_ent_id: The ID of the entity that is the affiliation of the claimer.
        epistemic_status: The epistemic status of the claim.
        sentiment_status: The sentiment status of the claim.
        claim_datetime: The datetime of the claim.
        location_ent_id: The ID of the entity that is the location of the claim.
        medium_ent_id: The ID of the entity that is the medium of the claim.
        description: The description of the claim.
    """
    evidence: tuple[EvidenceDraft, ...] = ()
    template_id: str
    x_ent_id: str
    claimer_ent_id: str
    affiliation_ent_id: str | None = None
    epistemic_status: EpistemicStatus
    sentiment_status: SentimentStatus
    claim_datetime: str | None = None
    location_ent_id: str | None = None
    medium_ent_id: str | None = None
    description: str = ""


###############################################################################
#                                   Schema                                    #
###############################################################################

def _label(identifier: str, text: str) -> str:
    """
    Create a labeled identifier for display purposes.
    
    Args:
        identifier: The identifier (e.g., "EntID_9")
        text: The text to display (e.g., "Salvador Illa")
        
    Returns:
        A labeled identifier string (e.g., "EntID_9: Salvador Illa")
    """
    text = _WHITESPACE.sub(" ", text).strip()
    if len(text) > MAX_LABEL_CHARS:
        text = text[:MAX_LABEL_CHARS - 3].rstrip() + "..."
    return f"{identifier}: {text}"


def _nullable_enum(values: list[str]) -> dict[str, Any]:
    """
    Create a nullable enum schema.
    
    Args:
        values: List of valid enum values
        
    Returns:
        A schema with the enum values and None
    """
    return {"enum": [*values, None]}


@dataclass(frozen=True)
class ClaimSchema:
    """
    The JSON schema for a claim frame, plus the mapping from enum values back to plain IDs.

    Attributes:
        json_schema: The schema of the whole answer: {"claims": [ClaimDraft, ...]}.
        id_style: How IDs appear as enum values.
        template_values: Enum value -> template ID.
        entity_values: Enum value -> KB ent_id.
        segment_refs: Allowed evidence segment references (always plain, e.g. "T1:segment-0").
    """
    json_schema: dict[str, Any]
    id_style: IdStyle
    template_values: dict[str, str] = field(repr=False)
    entity_values: dict[str, str] = field(repr=False)
    segment_refs: tuple[str, ...] = field(repr=False)

    def response_format(self) -> JsonSchemaFormat:
        """
        Return the JSON schema format for this schema.
        
        Returns:
            JsonSchemaFormat: The JSON schema format with name and json_schema
        """
        return JsonSchemaFormat(name=SCHEMA_NAME, json_schema=self.json_schema)

    def _normalize(self, draft: ClaimDraft) -> ClaimDraft:
        def _ent_value(value: str | None) -> str | None:
            return None if value is None else self.entity_values.get(value, value)

        return draft.model_copy(update={
            "template_id": self.template_values.get(draft.template_id, draft.template_id),
            "x_ent_id": _ent_value(draft.x_ent_id),
            "claimer_ent_id": _ent_value(draft.claimer_ent_id),
            "affiliation_ent_id": _ent_value(draft.affiliation_ent_id),
            "location_ent_id": _ent_value(draft.location_ent_id),
            "medium_ent_id": _ent_value(draft.medium_ent_id),
        })

    def parse(self, data: Any) -> list[ClaimDraft]:
        """
        Parse the raw JSON answer into a list of ClaimDraft objects.
        Labeled enum values are mapped back to plain IDs.
        Values that are not in the enum maps are kept as they are; validate.py will reject them.

        Raises:
            DraftParseError: if the answer is not {"claims": [ ... ]} or a claim lacks a required field.
        """
        if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
            raise DraftParseError('expected a JSON object {"claims": [...]}')

        drafts = []
        for i, raw in enumerate(data["claims"]):
            if not isinstance(raw, dict):
                raise DraftParseError(f"claims[{i}] is not a dictionary")
            try:
                draft = ClaimDraft.model_validate(raw)
            except ValidationError as e:
                fields = sorted({".".join(map(str, err["loc"])) for err in e.errors()})
                raise DraftParseError(f"claims[{i}]: invalid or missing field(s): {', '.join(fields)}") from None
            drafts.append(self._normalize(draft))
        return drafts


def build_claim_schema(
    ctx: DocumentContext,
    *,
    id_style: IdStyle = IdStyle.LABELED,
    max_claims: int | None = None,
) -> ClaimSchema:
    """
    Build a ClaimSchema from the given DocumentContext.
    
    Args:
        ctx: DocumentContext containing segments, entities, and templates.
        id_style: Whether to use labeled ("EntID_9: Salvador Illa") or plain ("EntID_9") IDs for entities
        max_claims: Maximum number of claims allowed (None for no limit)
        
    Returns:
        A ClaimSchema configured with the given parameters
    """
    if id_style is IdStyle.LABELED:
        template_values: dict[str, str] = {_label(t.template_id, t.template_text): str(t.template_id) for t in ctx.templates}
        entity_values: dict[str, str] = {_label(e.ent_id, e.entity_mention): e.ent_id for e in ctx.kb}
    else:
        template_values = {str(t.template_id): str(t.template_id) for t in ctx.templates}
        entity_values = {e.ent_id: e.ent_id for e in ctx.kb}

    segment_refs = tuple(s.ref for s in ctx.segments)
    templates = list(template_values)
    entities = list(entity_values)

    claim: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "evidence": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_EVIDENCE,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "segment_id": {"enum": list(segment_refs)},
                        "quote": {"type": "string", "minLength": 1, "maxLength": MAX_QUOTE_CHARS},
                    },
                    "required": ["segment_id", "quote"],
                },
            },
            "template_id": {"enum": templates},
            "x_ent_id": {"enum": entities},
            "claimer_ent_id": {"enum": entities},
            "affiliation_ent_id": _nullable_enum(entities),
            "epistemic_status": {"enum": [s.value for s in EpistemicStatus]},
            "sentiment_status": {"enum": [s.value for s in SentimentStatus]},
            "claim_datetime": {"anyOf": [{"type": "string", "pattern": CLAIM_DATETIME_PATTERN}, {"type": "null"}]},
            "location_ent_id": _nullable_enum(entities),
            "medium_ent_id": _nullable_enum(entities),
            "description": {"type": "string", "minLength": 1, "maxLength": MAX_DESCRIPTION_CHARS},
        },
    }
    claim["required"] = list(claim["properties"].keys())
    
    claims_array: dict[str, Any] = {
        "type": "array",
        "items": claim
    }
    if max_claims is not None:
        if max_claims < 1:
            raise ValueError("max_claims must be >= 1")
        claims_array["maxItems"] = max_claims

    json_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"claims": claims_array},
        "required": ["claims"],
    }

    return ClaimSchema(
        json_schema=json_schema,
        id_style=id_style,
        template_values=template_values,
        entity_values=entity_values,
        segment_refs=segment_refs,
    )
