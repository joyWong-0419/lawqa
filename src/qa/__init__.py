"""Legal QA: Agentic RAG (DeepSeek tool calling) -> dynamic evidence pool -> deterministic citation verification."""

from .context_builder import (
    BuiltContext,
    EvidenceCard,
    EvidencePool,
    build_evidence_context,
    sort_articles_for_context,
)
from .generator import (
    CitedBasis,
    DeepSeekQAGenerator,
    GeneratedAnswer,
    OfflineDemoGenerator,
    QAStreamEvent,
    build_user_prompt,
)
from .history import append_qa_history, load_recent_history
from .tools import LEGAL_TOOLS_SCHEMA, LegalToolExecutor, ToolCallRecord
from .verifier import (
    CitationCheckItem,
    InlineCitationCheck,
    VerificationReport,
    extract_citations,
    verify_answer,
)

__all__ = [
    "BuiltContext",
    "EvidenceCard",
    "EvidencePool",
    "build_evidence_context",
    "sort_articles_for_context",
    "CitedBasis",
    "DeepSeekQAGenerator",
    "GeneratedAnswer",
    "OfflineDemoGenerator",
    "QAStreamEvent",
    "build_user_prompt",
    "append_qa_history",
    "load_recent_history",
    "LEGAL_TOOLS_SCHEMA",
    "LegalToolExecutor",
    "ToolCallRecord",
    "CitationCheckItem",
    "InlineCitationCheck",
    "VerificationReport",
    "extract_citations",
    "verify_answer",
]
