# MIT License
# Copyright (c) 2026 Irfan Syazwan / Aexoryn RAG
"""
Aexoryn RAG - PII Detection and Redaction.

Uses Microsoft Presidio for named-entity-based PII recognition.
Falls back to regex-based detection if Presidio is unavailable.
All PII is masked before text is sent to external LLM APIs.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from aexoryn_rag.observability import get_logger, record_pii_redaction

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# PII Entity Types
# ---------------------------------------------------------------------------

PII_ENTITY_TYPES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "IP_ADDRESS",
    "LOCATION",
    "DATE_TIME",
    "NRP",            # National Registration / Passport
    "MEDICAL_LICENSE",
    "US_SSN",
    "US_BANK_NUMBER",
    "US_DRIVER_LICENSE",
    "US_PASSPORT",
    "UK_NHS",
    "CRYPTO",
    "URL",
]

# ---------------------------------------------------------------------------
# Presidio Integration
# ---------------------------------------------------------------------------

_presidio_available = False
_analyzer = None
_anonymizer = None

try:
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig

    _presidio_available = True
except ImportError:
    logger.warning(
        "presidio_unavailable",
        message="Microsoft Presidio not installed. Falling back to regex-based PII detection.",
    )


def _build_presidio_analyzer() -> "AnalyzerEngine":
    """Lazily build the Presidio AnalyzerEngine with spaCy NLP backend."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
    }
    provider = NlpEngineProvider(nlp_configuration=configuration)
    nlp_engine = provider.create_engine()
    return AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])


def _get_presidio_engines() -> Tuple["AnalyzerEngine", "AnonymizerEngine"]:
    """Return (analyzer, anonymizer), initializing lazily on first call."""
    global _analyzer, _anonymizer
    if _analyzer is None:
        from presidio_anonymizer import AnonymizerEngine
        _analyzer = _build_presidio_analyzer()
        _anonymizer = AnonymizerEngine()
    return _analyzer, _anonymizer


# ---------------------------------------------------------------------------
# Regex Fallback Patterns
# ---------------------------------------------------------------------------

_REGEX_PII_PATTERNS: Dict[str, re.Pattern] = {
    "EMAIL_ADDRESS": re.compile(
        r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
    ),
    "PHONE_NUMBER": re.compile(
        r"(\+?\d{1,3}[\s\-]?)?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}"
    ),
    "CREDIT_CARD": re.compile(
        r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|"
        r"3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b"
    ),
    "IP_ADDRESS": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
    ),
    "US_SSN": re.compile(r"\b(?!000|666|9\d{2})\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}\b"),
    "URL": re.compile(r"https?://[^\s<>\"']+|www\.[^\s<>\"']+"),
    "IBAN_CODE": re.compile(r"\b[A-Z]{2}[0-9]{2}[A-Z0-9]{4}[0-9]{7}([A-Z0-9]?){0,16}\b"),
}

# ---------------------------------------------------------------------------
# Core Redaction Result
# ---------------------------------------------------------------------------


@dataclass
class RedactionResult:
    """Result of a PII redaction operation."""

    original_text: str
    redacted_text: str
    detected_entities: List[str] = field(default_factory=list)
    entity_count: int = 0
    pii_detected: bool = False
    redaction_map: Dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Redaction Strategies
# ---------------------------------------------------------------------------


def _mask_with_placeholder(entity_type: str) -> str:
    """Return a readable placeholder like <EMAIL_ADDRESS>."""
    return f"<{entity_type}>"


def _mask_with_hash(value: str, entity_type: str) -> str:
    """Replace with a deterministic short hash (preserves referential equality)."""
    digest = hashlib.sha256(value.encode()).hexdigest()[:8].upper()
    return f"<{entity_type}_{digest}>"


# ---------------------------------------------------------------------------
# Presidio-based Redaction
# ---------------------------------------------------------------------------


def _redact_with_presidio(
    text: str,
    language: str = "en",
    strategy: str = "placeholder",
) -> RedactionResult:
    """
    Detect and redact PII using Microsoft Presidio.

    strategy: 'placeholder' (default) | 'hash' | 'remove'
    """
    from presidio_anonymizer.entities import OperatorConfig

    analyzer, anonymizer = _get_presidio_engines()

    results = analyzer.analyze(text=text, language=language, entities=PII_ENTITY_TYPES)

    if not results:
        return RedactionResult(original_text=text, redacted_text=text, pii_detected=False)

    detected = sorted({r.entity_type for r in results})

    if strategy == "remove":
        operators = {et: OperatorConfig("remove") for et in detected}
    elif strategy == "hash":
        operators = {
            et: OperatorConfig("hash", {"hash_type": "sha256"}) for et in detected
        }
    else:  # placeholder
        operators = {
            et: OperatorConfig("replace", {"new_value": f"<{et}>"}) for et in detected
        }

    anonymized = anonymizer.anonymize(
        text=text, analyzer_results=results, operators=operators
    )

    record_pii_redaction(detected)
    logger.info(
        "pii_redacted",
        entity_types=detected,
        entity_count=len(results),
        strategy=strategy,
    )

    return RedactionResult(
        original_text=text,
        redacted_text=anonymized.text,
        detected_entities=detected,
        entity_count=len(results),
        pii_detected=True,
    )


# ---------------------------------------------------------------------------
# Regex-based Fallback Redaction
# ---------------------------------------------------------------------------


def _redact_with_regex(
    text: str,
    strategy: str = "placeholder",
) -> RedactionResult:
    """
    Fallback PII redaction using regex patterns.

    Less accurate than Presidio but has zero ML dependencies.
    """
    redacted = text
    detected: List[str] = []
    redaction_map: Dict[str, str] = {}

    for entity_type, pattern in _REGEX_PII_PATTERNS.items():
        matches = pattern.findall(redacted)
        if matches:
            detected.append(entity_type)
            if strategy == "hash":
                def replacer(m: re.Match) -> str:
                    return _mask_with_hash(m.group(0), entity_type)
                redacted = pattern.sub(replacer, redacted)
            elif strategy == "remove":
                redacted = pattern.sub("", redacted)
            else:
                placeholder = _mask_with_placeholder(entity_type)
                redacted = pattern.sub(placeholder, redacted)
                for match in set(matches if isinstance(matches[0], str) else [m[0] if isinstance(m, tuple) else m for m in matches]):
                    redaction_map[str(match)] = placeholder

    if detected:
        record_pii_redaction(detected)
        logger.info(
            "pii_redacted_regex",
            entity_types=detected,
            strategy=strategy,
        )

    return RedactionResult(
        original_text=text,
        redacted_text=redacted,
        detected_entities=detected,
        entity_count=len(detected),
        pii_detected=bool(detected),
        redaction_map=redaction_map,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def redact_pii(
    text: str,
    language: str = "en",
    strategy: str = "placeholder",
) -> RedactionResult:
    """
    Detect and redact PII from text.

    Uses Presidio if available; falls back to regex patterns.

    Args:
        text: Input text that may contain PII.
        language: ISO 639-1 language code (default: 'en').
        strategy: Redaction strategy — 'placeholder', 'hash', or 'remove'.

    Returns:
        RedactionResult with redacted text and metadata.
    """
    if not text or not text.strip():
        return RedactionResult(original_text=text, redacted_text=text)

    if _presidio_available:
        try:
            return _redact_with_presidio(text, language=language, strategy=strategy)
        except Exception as exc:
            logger.warning(
                "presidio_redaction_failed",
                error=str(exc),
                fallback="regex",
            )

    return _redact_with_regex(text, strategy=strategy)


def redact_document_chunks(
    chunks: List[str],
    language: str = "en",
    strategy: str = "placeholder",
) -> List[RedactionResult]:
    """
    Batch-redact PII across a list of document chunks.

    Returns a list of RedactionResult objects in the same order.
    """
    return [redact_pii(chunk, language=language, strategy=strategy) for chunk in chunks]


def contains_pii(text: str, language: str = "en") -> bool:
    """
    Quick check: does the text contain any PII?

    More efficient than full redaction when you only need a boolean signal.
    """
    result = redact_pii(text, language=language)
    return result.pii_detected
