"""
LLM joint extraction with N-fold sampling.
Turn a DocumentContext into a list of ClaimDraft objects.

An extractor never sees the cache or the backend. It talks to an LLMClient, which 
may be a CachedLLMClient around a real server or a FakeLLMClient in tests.

Retries are split across layers:
- transport errors are retried inside the LLM client, below the cache;
- unusable answers are retried here, above the cache, at most `max_retries` times.
  Each retry is a new request with its own cache key:
    * truncated output -> the same messages with a larger max_tokens;
    * invalid JSON or wrong shape -> the conversation plus the bad answer and a short repair message.
  If all attempts fail, the sample counts as empty (ok=False), which the report keeps apart from
  a sample that legitimately found no claims.

LLM errors (e.g., server unavailable, request rejected, cache miss in replay mode) are not caught here:
the pipeline records them for the document and carries on with the others.
"""

from __future__ import annotations

from collections.abc import Sequence
from crux.domain.ids import RootUID
from crux.llm.base import (
    LLMClient,
    LLMRequest,
    LLMResponse,
    Message,
    OutputParseError,
    SamplingParams,
)
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from .context import DocumentContext
from .schema import (
    ClaimDraft,
    ClaimSchema,
    DraftParseError,
    IdStyle,
    build_claim_schema,
)


###############################################################################
#                                  Protocols                                  #
###############################################################################

@runtime_checkable
class PromptBuilder(Protocol):
    """
    Renders the messages for an extraction request.
    Implemented by prompting.py; the extractor only decides when to ask and how to retry.
    """

    def messages(self, ctx: DocumentContext, schema: ClaimSchema) -> tuple[Message, ...]:
        """System prompt first (shared by all documents, for the server's prefix cache), then the document."""
        ...

    def repair_message(self, error: str) -> Message:
        """The user turn that follows an unusable answer, e.g. "Your answer was invalid: <error>. ..."."""
        ...


@dataclass(frozen=True)
class Attempt:
    """
    One model call made for a sample.
    """
    request: LLMRequest
    response: LLMResponse
    error: str | None          # None if the answer was usable


@dataclass(frozen=True)
class ExtractionResult:
    """
    The outcome of one sample for one document.

    Attributes:
        root_uid: The document's root UID.
        sample_index: The k-th sample.
        drafts: The drafts of the last, usable attempt; empty if ok is False.
        ok: False if no attempt produced a usable answer.
        attempts: Every call made, in order (for runs/<run_id>/raw/ and error analysis).
    """
    root_uid: RootUID
    sample_index: int
    drafts: tuple[ClaimDraft, ...]
    ok: bool
    attempts: tuple[Attempt, ...]

    @property
    def error(self) -> str | None:
        if self.ok:
            return None
        else:
            if self.attempts:
                return self.attempts[-1].error
            else:
                return "no attempt made"

    @property
    def n_retries(self) -> int:
        return max(len(self.attempts) - 1, 0)


@runtime_checkable
class Extractor(Protocol):
    """
    An extractor that takes a DocumentContext as input and returns a list of ClaimDraft objects.
    Implementations must be thread-safe.
    """
    def extract(self, ctx: DocumentContext, sample_index: int = 0) -> ExtractionResult: ...


###############################################################################
#                             Single-pass extractor                           #
###############################################################################

class SinglePassExtractor:
    """
    A single-pass claim frame extractor that applies document-level joint extraction.
    Each call of this extractor reads a whole document, its KB and the claim templates and returns all extracted claim frames.

    Args:
        client: The LLM client (usually a CachedLLMClient).
        prompts: Renders the messages.
        sampling: Sampling parameters of the run; the seed of sample k is sampling.seed + k.
        thinking: Thinking mode on/off; None keeps the model's default.
        id_style: How IDs appear in the schema enums, either PLAIN ("EntID_9") or LABELED ("EntID_9: Salvador Illa").
        max_claims: Upper bound on claims per answer (None: no bound).
        max_retries: Retries after an unusable answer.
        max_tokens_cap: Upper bound for max_tokens when a truncated answer is retried.
    """
    def __init__(
        self,
        client: LLMClient,
        prompts: PromptBuilder,
        sampling: SamplingParams,
        *,
        thinking: bool | None = None,
        id_style: IdStyle = IdStyle.LABELED,
        max_claims: int | None = None,
        max_retries: int = 2,
        max_tokens_cap: int | None = None,
    ):
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_tokens_cap is not None and max_tokens_cap < sampling.max_tokens:
            raise ValueError("max_tokens_cap must be >= sampling.max_tokens")
        self.client = client
        self.prompts = prompts
        self.sampling = sampling
        self.thinking = thinking
        self.id_style = id_style
        self.max_claims = max_claims
        self.max_retries = max_retries
        self.max_tokens_cap = max_tokens_cap if max_tokens_cap is not None else sampling.max_tokens * 4

    def build_schema(self, ctx: DocumentContext) -> ClaimSchema:
        """
        Constructs the ClaimSchema for a document using extractor settings.

        Args:
            ctx: DocumentContext containing segments, entities, and templates.
            
        Returns:
            A ClaimSchema configured with the given parameters.
        """
        return build_claim_schema(ctx, id_style=self.id_style, max_claims=self.max_claims)

    def first_request(self, ctx: DocumentContext, schema: ClaimSchema, sample_index: int) -> LLMRequest:
        """
        Constructs the first LLMRequest for a document using extractor settings.
        
        Args:
            ctx: DocumentContext containing segments, entities, and templates.
            schema: ClaimSchema to use for the request.
            sample_index: Index of the sample to use for seeding.
            
        Returns:
            An LLMRequest configured with the given parameters.
        """
        if sample_index < 0:
            raise ValueError("sample_index must be >= 0")
        
        return LLMRequest(
            messages=self.prompts.messages(ctx, schema),
            response_format=schema.response_format(),
            sampling=self.sampling.model_copy(update={"seed": self.sampling.seed + sample_index}),
            sample_index=sample_index,
            thinking=self.thinking,
            label=f"{ctx.root_uid}#{sample_index}",
        )

    def _repair_request(self, request: LLMRequest, response: LLMResponse, error: str) -> LLMRequest | None:
        """
        The next request after an unusable answer, or None if nothing can be changed.

        Args:
            request: An LLMRequest configured with the given parameters.
            response: The raw result of an LLM call.
            error: The error description.

        Returns:
            A new LLMRequest, or None if nothing can be changed.
        """
        if response.truncated:
            # Re-asking with the truncated text would only waste context: give the model more token budget.
            new_max = min(request.sampling.max_tokens * 2, self.max_tokens_cap)
            if new_max <= request.sampling.max_tokens:
                return None
            return request.model_copy(update={
                "sampling": request.sampling.model_copy(update={"max_tokens": new_max})
            })
        messages: Sequence[Message] = (
            *request.messages,
            Message.assistant(response.text),
            self.prompts.repair_message(error),
        )
        return request.model_copy(update={"messages": tuple(messages)})

    def extract(self, ctx: DocumentContext, sample_index: int = 0) -> ExtractionResult:
        """
        Performs claim frame extraction.
        Produces an ExtractionResult for a given DocumentContext.

        Args:
            ctx: DocumentContext containing segments, entities, and templates.
            sample_index: Index of the sample to use for seeding.

        Returns:
            ExtractionResult containing the extracted claim frames and metadata.
        """
        schema = self.build_schema(ctx)
        request = self.first_request(ctx, schema, sample_index)
        attempts: list[Attempt] = []

        for n in range(self.max_retries + 1):
            response = self.client.generate(request)
            try:
                drafts = schema.parse(response.parse_json())
            # In case an unusable answer, retry with a repair request.
            except (OutputParseError, DraftParseError) as e:
                attempts.append(Attempt(request, response, str(e)))
                if n == self.max_retries:
                    break
                next_request = self._repair_request(request, response, str(e))
                if next_request is None:    # no way to change the request
                    break
                request = next_request
                continue
            attempts.append(Attempt(request, response, None))
            # If any attempt succeeds, then return the result immediately and the extraction is terminated.
            return ExtractionResult(
                ctx.root_uid,
                sample_index,
                tuple(drafts),
                True,
                tuple(attempts),
            )
        # If all attempts fail, then return an extraction result with empty drafts, a failure flag, and all failed attempts.
        return ExtractionResult(ctx.root_uid, sample_index, (), False, tuple(attempts))
