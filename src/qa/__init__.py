"""Legal QA MVP: Top-K evidence -> DeepSeek structured answer -> deterministic citation verification."""

from .context_builder import BuiltContext, EvidenceCard, build_evidence_context, sort_articles_for_context
from .generator import (
    CitedBasis,
    DeepSeekQAGenerator,
    GeneratedAnswer,
    OfflineDemoGenerator,
    build_user_prompt,
)
from .verifier import (
    CitationCheckItem,
    InlineCitationCheck,
    VerificationReport,
    extract_citations,
    extract_quantities,
    verify_answer,
)

__all__ = [
    "BuiltContext",
    "EvidenceCard",
    "build_evidence_context",
    "sort_articles_for_context",
    "CitedBasis",
    "DeepSeekQAGenerator",
    "GeneratedAnswer",
    "OfflineDemoGenerator",
    "build_user_prompt",
    "CitationCheckItem",
    "InlineCitationCheck",
    "VerificationReport",
    "extract_citations",
    "extract_quantities",
    "verify_answer",
]
