"""
Speech Analysis Service
-----------------------
Transcribes audio using OpenAI Whisper, then analyses:
  - Filler word frequency
  - Confidence score (based on vocabulary richness + filler rate)
  - Word count
"""

import io
import json
import re
import tempfile
import os
from typing import Dict

import whisper

# ---------------------------------------------------------------------------
# Common filler words and hesitation markers
# ---------------------------------------------------------------------------
FILLER_WORDS = [
    "um", "uh", "like", "you know", "basically", "literally",
    "actually", "kind of", "sort of", "i mean", "right",
    "so", "well", "okay", "hmm", "er", "ah",
]

from functools import lru_cache

@lru_cache(maxsize=1)
def _load_whisper_model():
    return whisper.load_model("base")


def _get_whisper_model():
    return _load_whisper_model()


def transcribe_audio(file_bytes: bytes, file_ext: str = ".wav") -> str:
    """
    Transcribe audio file bytes to text using Whisper.
    Writes to a temp file since Whisper needs a file path.
    """
    model = _get_whisper_model()
    with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        result = model.transcribe(tmp_path, language="en")
        return result.get("text", "").strip()
    finally:
        os.unlink(tmp_path)


def detect_filler_words(transcript: str) -> Dict[str, int]:
    """
    Count occurrences of each filler word in the transcript.
    Returns {filler_word: count} — only includes words that appear ≥1 time.
    """
    lower = transcript.lower()
    counts: Dict[str, int] = {}
    for filler in FILLER_WORDS:
        pattern = r"\b" + re.escape(filler) + r"\b"
        matches = len(re.findall(pattern, lower))
        if matches > 0:
            counts[filler] = matches
    return counts


def compute_confidence_score(transcript: str, filler_counts: Dict[str, int]) -> float:
    """
    Heuristic confidence score (0–100) based on:
    - Filler word density (lower is better): -40 pts max penalty
    - Vocabulary richness (type-token ratio): up to +40 pts
    - Sentence length variability: up to +20 pts
    """
    words = transcript.split()
    word_count = len(words)

    if word_count == 0:
        return 0.0

    # --- Filler density penalty ---
    total_fillers = sum(filler_counts.values())
    filler_rate = total_fillers / word_count
    filler_penalty = min(40, filler_rate * 200)  # 20% filler rate → full penalty

    # --- Vocabulary richness (type-token ratio) ---
    unique_words = len(set(w.lower() for w in words if w.isalpha()))
    ttr = unique_words / word_count
    vocab_score = min(40, ttr * 80)

    # --- Sentence length variability (consistent length = good) ---
    sentences = re.split(r"[.!?]+", transcript)
    sent_lengths = [len(s.split()) for s in sentences if s.strip()]
    if len(sent_lengths) > 1:
        avg_len = sum(sent_lengths) / len(sent_lengths)
        variance = sum((l - avg_len) ** 2 for l in sent_lengths) / len(sent_lengths)
        # Low variance = consistent pacing
        structure_score = max(0, 20 - variance * 0.1)
    else:
        structure_score = 10.0

    score = max(0.0, min(100.0, vocab_score + structure_score - filler_penalty + 20))
    return round(score, 1)


def analyse_speech(file_bytes: bytes, file_ext: str = ".wav") -> Dict:
    """
    Full speech analysis pipeline.
    Returns:
        {
            transcript: str,
            filler_words: {word: count},
            confidence_score: float,
            word_count: int,
        }
    """
    transcript = transcribe_audio(file_bytes, file_ext)
    filler_words = detect_filler_words(transcript)
    word_count = len(transcript.split())
    confidence_score = compute_confidence_score(transcript, filler_words)

    return {
        "transcript": transcript,
        "filler_words": filler_words,
        "confidence_score": confidence_score,
        "word_count": word_count,
    }
