# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - Query Transformation Engine.

Implements three strategies to improve retrieval accuracy:

1. HyDE (Hypothetical Document Embeddings):
   Generate a fake answer document, embed it, and use that vector
   to retrieve real documents that look like the hypothetical answer.

2. Query Rewriting:
   Rephrase the query to be more specific, remove ambiguity,
   and expand acronyms.

3. Multi-Query:
   Generate N alternative phrasings of the query and merge
   all retrieval results before reranking.
"""

from __future__ import annotations

import asyncio
from typing import List, Optional

from aexoryn_rag.config import Settings, get_settings
from aexoryn_rag.observability import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# LLM Client Helper
# ---------------------------------------------------------------------------


async def _call_llm(
    prompt: str,
    system: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.3,
    max_tokens: int = 512,
) -> str:
    """Thin async wrapper around the OpenAI chat completion API."""
    import openai

    client = openai.AsyncOpenAI(api_key=api_key)
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# HyDE — Hypothetical Document Embeddings
# ---------------------------------------------------------------------------


_HYDE_SYSTEM = (
    "You are a technical expert. Write a brief, factual passage (3-5 sentences) "
    "that would directly answer the user's question. "
    "Write as if it is an excerpt from an official document or knowledge base. "
    "Do NOT include phrases like 'I think' or 'According to'. "
    "Do NOT ask for clarification. Just write the passage."
)


async def hyde_transform(
    query: str,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Generate a hypothetical answer document for the query.

    The returned text is used as the embedding input instead of the query.
    This bridges the vocabulary gap between question and document styles.
    """
    logger.debug("hyde_transform_start", query_preview=query[:80])
    try:
        hypothetical_doc = await _call_llm(
            prompt=f"Question: {query}",
            system=_HYDE_SYSTEM,
            api_key=api_key,
            model=model,
            temperature=0.4,
            max_tokens=256,
        )
        logger.debug("hyde_transform_complete", doc_preview=hypothetical_doc[:80])
        return hypothetical_doc
    except Exception as exc:
        logger.warning("hyde_transform_failed", error=str(exc), fallback="original_query")
        return query


# ---------------------------------------------------------------------------
# Query Rewriting
# ---------------------------------------------------------------------------


_REWRITE_SYSTEM = (
    "You are a search query optimizer. "
    "Rewrite the user's query to be more specific, clear, and effective for document retrieval. "
    "Rules:\n"
    "- Expand acronyms and abbreviations.\n"
    "- Remove vague words (e.g., 'stuff', 'things', 'some').\n"
    "- Add relevant technical terms if implied.\n"
    "- Keep it concise (max 2 sentences).\n"
    "- Output ONLY the rewritten query. No preamble."
)


async def rewrite_query(
    query: str,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Rewrite a vague or ambiguous query for better retrieval.

    Falls back to original query on any error.
    """
    logger.debug("query_rewrite_start", query_preview=query[:80])
    try:
        rewritten = await _call_llm(
            prompt=query,
            system=_REWRITE_SYSTEM,
            api_key=api_key,
            model=model,
            temperature=0.2,
            max_tokens=128,
        )
        # Sanity check: don't use the rewrite if it became much longer
        if len(rewritten) > len(query) * 3:
            logger.debug("query_rewrite_rejected_too_long")
            return query
        logger.debug("query_rewrite_complete", rewritten_preview=rewritten[:80])
        return rewritten
    except Exception as exc:
        logger.warning("query_rewrite_failed", error=str(exc), fallback="original_query")
        return query


# ---------------------------------------------------------------------------
# Multi-Query Generation
# ---------------------------------------------------------------------------


_MULTI_QUERY_SYSTEM = (
    "You are a search expert. Generate {n} alternative search queries for the given question. "
    "Each query should approach the question from a slightly different angle "
    "to maximize recall from a document retrieval system. "
    "Output ONLY the queries, one per line, no numbering, no preamble."
)


async def generate_multi_queries(
    query: str,
    api_key: str,
    n: int = 3,
    model: str = "gpt-4o-mini",
) -> List[str]:
    """
    Generate N alternative phrasings of the query.

    Returns a list including the original query plus N alternatives.
    """
    logger.debug("multi_query_start", n=n, query_preview=query[:80])
    try:
        system = _MULTI_QUERY_SYSTEM.format(n=n)
        response = await _call_llm(
            prompt=query,
            system=system,
            api_key=api_key,
            model=model,
            temperature=0.7,
            max_tokens=256,
        )
        alternatives = [
            line.strip()
            for line in response.splitlines()
            if line.strip() and len(line.strip()) > 10
        ]
        queries = [query] + alternatives[:n]
        logger.debug("multi_query_complete", total_queries=len(queries))
        return queries
    except Exception as exc:
        logger.warning("multi_query_failed", error=str(exc), fallback="original_query")
        return [query]


# ---------------------------------------------------------------------------
# Step-Back Prompting
# ---------------------------------------------------------------------------


_STEPBACK_SYSTEM = (
    "You are a reasoning expert. Given a specific question, "
    "generate a more general 'step-back' question that addresses "
    "the underlying principle or concept. This helps retrieve foundational context. "
    "Output ONLY the step-back question. No preamble."
)


async def step_back_query(
    query: str,
    api_key: str,
    model: str = "gpt-4o-mini",
) -> str:
    """
    Generate a more general version of the query for broader context retrieval.

    Example: 'What is the refund policy for order #1234?' →
             'What is the general refund policy?'
    """
    try:
        return await _call_llm(
            prompt=query,
            system=_STEPBACK_SYSTEM,
            api_key=api_key,
            model=model,
            temperature=0.3,
            max_tokens=128,
        )
    except Exception as exc:
        logger.warning("step_back_failed", error=str(exc))
        return query


# ---------------------------------------------------------------------------
# QueryTransformer — Unified Interface
# ---------------------------------------------------------------------------


class QueryTransformer:
    """
    Applies the configured transformation strategy to a user query.

    Supported strategies: 'hyde', 'rewrite', 'multi_query', 'none'
    """

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or get_settings()

    def _get_api_key(self) -> Optional[str]:
        return self._settings.openai_api_key

    async def transform(
        self,
        query: str,
        strategy: str = "hyde",
    ) -> str:
        """
        Apply the selected transformation and return the transformed query.

        For 'multi_query', returns the original query (retrieval uses all variants).
        Use ``generate_variants`` for multi-query retrieval.
        """
        api_key = self._get_api_key()
        if not api_key:
            logger.warning("no_api_key_for_query_transform_skipping")
            return query

        model = self._settings.llm_model

        if strategy == "hyde" and self._settings.hyde_enabled:
            return await hyde_transform(query, api_key=api_key, model=model)

        if strategy == "rewrite" and self._settings.query_rewrite_enabled:
            return await rewrite_query(query, api_key=api_key, model=model)

        if strategy == "multi_query":
            # For multi_query, we return the original; caller must use generate_variants
            return query

        return query

    async def generate_variants(
        self,
        query: str,
    ) -> List[str]:
        """
        Generate multiple query variants for multi-query retrieval.

        Always includes the original query as the first element.
        """
        api_key = self._get_api_key()
        if not api_key or not self._settings.multi_query_enabled:
            return [query]

        return await generate_multi_queries(
            query=query,
            api_key=api_key,
            n=self._settings.max_query_variants,
            model=self._settings.llm_model,
        )
