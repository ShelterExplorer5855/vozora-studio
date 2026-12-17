"""Segmentación inteligente de textos largos preservando frases, párrafos y pausas."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import List


# Abreviaturas frecuentes en español e inglés que no deben disparar corte de oración.
_ABBREVIATIONS = (
    "sr",
    "sra",
    "srta",
    "dr",
    "dra",
    "prof",
    "ing",
    "lic",
    "arq",
    "etc",
    "ej",
    "p.ej",
    "pag",
    "pág",
    "núm",
    "num",
    "vol",
    "cap",
    "art",
    "aprox",
    "tel",
    "av",
    "avda",
    "mr",
    "mrs",
    "ms",
    "st",
    "vs",
    "jr",
    "fig",
)

_ABBREV_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")\.",
    re.IGNORECASE,
)
_DECIMAL_PATTERN = re.compile(r"(?<=\d)\.(?=\d)")
_INITIALS_PATTERN = re.compile(r"\b([A-ZÁÉÍÓÚÑ])\.(?=\s*[A-ZÁÉÍÓÚÑ]\.?)")
_DOT_PLACEHOLDER = "\uE000"

# Corte de oración tras puntuación fuerte seguida de espacio (con o sin cierre de comillas/paréntesis).
_SENTENCE_SPLIT_RE = re.compile(r'(?:(?<=[.!?…])|(?<=[.!?…]["»”\)\]]))\s+')
# Corte secundario en cláusulas largas.
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[;:,—–])\s+")


@dataclass(frozen=True)
class SegmentationConfig:
    """Parámetros de segmentación y pausas configurables."""

    max_chars: int = 350
    min_chars: int = 60
    sentence_pause_ms: int = 350
    paragraph_pause_ms: int = 850

    def __post_init__(self) -> None:
        if self.max_chars < 50:
            raise ValueError("max_chars debe ser al menos 50 caracteres.")
        if self.min_chars < 0:
            raise ValueError("min_chars no puede ser negativo.")
        if self.min_chars > self.max_chars:
            raise ValueError("min_chars no puede superar max_chars.")
        if self.sentence_pause_ms < 0 or self.paragraph_pause_ms < 0:
            raise ValueError("Las pausas en milisegundos deben ser >= 0.")


@dataclass(frozen=True)
class TextSegment:
    """Segmento listo para síntesis secuencial."""

    index: int
    text: str
    paragraph_index: int
    is_paragraph_end: bool
    pause_after_ms: int
    text_hash: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def compute_text_hash(text: str) -> str:
    """Hash SHA-256 corto del texto normalizado para trazabilidad y recuperación."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _protect_non_terminal_dots(text: str) -> str:
    protected = _DECIMAL_PATTERN.sub(_DOT_PLACEHOLDER, text)
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(1) + _DOT_PLACEHOLDER, protected)
    protected = _INITIALS_PATTERN.sub(lambda m: m.group(1) + _DOT_PLACEHOLDER, protected)
    return protected


def _restore_dots(text: str) -> str:
    return text.replace(_DOT_PLACEHOLDER, ".")


def split_into_sentences(paragraph: str) -> List[str]:
    """Divide un párrafo en oraciones respetando abreviaturas, decimales e iniciales."""
    cleaned = re.sub(r"\s+", " ", paragraph).strip()
    if not cleaned:
        return []
    protected = _protect_non_terminal_dots(cleaned)
    raw_sentences = _SENTENCE_SPLIT_RE.split(protected)
    return [_restore_dots(s).strip() for s in raw_sentences if s.strip()]


def _split_long_sentence(sentence: str, max_chars: int) -> List[str]:
    """Divide una oración excesivamente larga respetando cláusulas y palabras."""
    if len(sentence) <= max_chars:
        return [sentence]

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    packed: List[str] = []
    current = ""

    for clause in clauses:
        if len(clause) > max_chars:
            if current:
                packed.append(current)
                current = ""
            packed.extend(_split_by_words(clause, max_chars))
            continue

        candidate = f"{current} {clause}".strip() if current else clause
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                packed.append(current)
            current = clause

    if current:
        packed.append(current)

    return packed


def _split_by_words(text: str, max_chars: int) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    current = ""

    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Corte duro solo si una palabra individual excede max_chars.
            for pos in range(0, len(word), max_chars):
                chunks.append(word[pos : pos + max_chars])
            continue

        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word

    if current:
        chunks.append(current)

    return chunks


def segment_text(
    text: str,
    config: SegmentationConfig | None = None,
) -> List[TextSegment]:
    """Divide un texto (corto o largo) en segmentos coherentes con metadatos de pausa.

    - Respeta límites de párrafo (`\\n\\n`) y nunca fusiona párrafos distintos en un mismo
      segmento para conservar el ritmo prosódico y aplicar ``paragraph_pause_ms``.
    - Dentro de cada párrafo, agrupa oraciones hasta ``config.max_chars`` sin cortar
      oraciones a la mitad salvo que una sola oración exceda ``max_chars``.
    - El último segmento siempre tiene ``pause_after_ms = 0``.
    """
    cfg = config or SegmentationConfig()
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    raw_paragraphs = [
        p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()
    ]

    preliminary: List[tuple[str, int, bool]] = []

    for para_idx, raw_para in enumerate(raw_paragraphs):
        sentences = split_into_sentences(raw_para)
        if not sentences:
            continue

        para_chunks: List[str] = []
        current = ""

        for sentence in sentences:
            pieces = _split_long_sentence(sentence, cfg.max_chars)
            for piece in pieces:
                candidate = f"{current} {piece}".strip() if current else piece
                if current and len(candidate) > cfg.max_chars:
                    para_chunks.append(current)
                    current = piece
                else:
                    current = candidate

        if current:
            para_chunks.append(current)

        # Si el último bloque del párrafo quedó demasiado corto, intentar reequilibrarlo
        # solo si cabe junto al bloque anterior sin superar max_chars.
        if (
            len(para_chunks) >= 2
            and len(para_chunks[-1]) < cfg.min_chars
            and len(para_chunks[-2]) + 1 + len(para_chunks[-1]) <= cfg.max_chars
        ):
            para_chunks[-2] = f"{para_chunks[-2]} {para_chunks[-1]}"
            para_chunks.pop()

        last_chunk_idx = len(para_chunks) - 1
        for chunk_idx, chunk_text in enumerate(para_chunks):
            preliminary.append((chunk_text, para_idx, chunk_idx == last_chunk_idx))

    total = len(preliminary)
    segments: List[TextSegment] = []
    for idx, (chunk_text, para_idx, is_para_end) in enumerate(preliminary):
        if idx == total - 1:
            pause_ms = 0
        elif is_para_end:
            pause_ms = cfg.paragraph_pause_ms
        else:
            pause_ms = cfg.sentence_pause_ms

        segments.append(
            TextSegment(
                index=idx,
                text=chunk_text,
                paragraph_index=para_idx,
                is_paragraph_end=is_para_end,
                pause_after_ms=pause_ms,
                text_hash=compute_text_hash(chunk_text),
            )
        )

    return segments
