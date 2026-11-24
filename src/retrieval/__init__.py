"""High-precision legal article retrieval engine (Hybrid + Graph + Rerank + Query Adapter)."""

from .schemas import (
    AdaptedQuery,
    ArticleRecord,
    LegalSourceMeta,
    RelatedArticleRef,
    RetrievalResult,
    RetrievalTrace,
    RetrievedArticle,
    RouteResult,
    SubQuery,
)

__all__ = [
    "AdaptedQuery",
    "ArticleRecord",
    "LegalSourceMeta",
    "RelatedArticleRef",
    "RetrievalResult",
    "RetrievalTrace",
    "RetrievedArticle",
    "RouteResult",
    "SubQuery",
]
