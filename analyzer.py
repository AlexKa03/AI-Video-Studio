"""
analyzer.py
-----------
Engagement analysis using Hugging Face zero-shot classification.
Includes penalties for silence-heavy and intro/outro segments.
"""

from transformers import pipeline
import torch
import re


# Common intro/outro phrases that should be penalized
_INTRO_OUTRO_PATTERNS = [
    r"hey guys",
    r"welcome (to|back)",
    r"what'?s up",
    r"don'?t forget to subscribe",
    r"hit the (like|bell|notification)",
    r"leave a comment",
    r"see you (in the )?next",
    r"thank(s| you) for watching",
    r"before we (start|begin|get into)",
    r"make sure (to|you)",
    r"link in the description",
    r"sponsored by",
    r"today we'?(re| are) going to",
    r"let me know in the comments",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _INTRO_OUTRO_PATTERNS]


class EngagementAnalyzer:
    def __init__(self, model_name="facebook/bart-large-mnli"):
        print(f"[Analyzer] Loading zero-shot model '{model_name}'...")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[Analyzer] Using device: {device}")
        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )
        self.labels = [
            "highly engaging, viral, entertaining",
            "informative overview",
            "boring, ordinary, filler",
        ]

    def _compute_penalties(self, chunk: dict) -> float:
        """
        Compute a penalty multiplier (0.0 to 1.0) for a chunk.
        Lower = more penalized. Returns 1.0 for no penalty.
        """
        penalty = 1.0
        text = chunk.get("text", "")
        duration = chunk.get("duration", chunk.get("end", 0) - chunk.get("start", 0))
        word_count = chunk.get("word_count", len(text.split()))

        # Penalty 1: Silence-heavy chunks (few words relative to duration)
        # A normal speaking rate is ~2.5 words/sec. Below 1.0 words/sec is suspicious.
        if duration > 0:
            words_per_sec = word_count / duration
            if words_per_sec < 0.5:
                # Very silence-heavy — likely music or dead air
                penalty *= 0.3
                print(f"[Analyzer] Heavy silence penalty ({words_per_sec:.1f} w/s): {text[:50]}...")
            elif words_per_sec < 1.0:
                # Somewhat sparse
                penalty *= 0.6
                print(f"[Analyzer] Light silence penalty ({words_per_sec:.1f} w/s): {text[:50]}...")

        # Penalty 2: Intro/outro phrases
        intro_matches = sum(1 for pat in _COMPILED_PATTERNS if pat.search(text))
        if intro_matches >= 3:
            penalty *= 0.2
            print(f"[Analyzer] Heavy intro/outro penalty ({intro_matches} matches): {text[:50]}...")
        elif intro_matches >= 1:
            penalty *= 0.5
            print(f"[Analyzer] Light intro/outro penalty ({intro_matches} matches): {text[:50]}...")

        # Penalty 3: Very short text (likely a transition or label)
        if word_count < 5 and duration > 5:
            penalty *= 0.4

        return penalty

    def analyze_chunks(self, chunks):
        print(f"[Analyzer] Scoring {len(chunks)} chunks for engagement...")

        # Filter out chunks that are too short to classify meaningfully
        valid = [c for c in chunks if len(c["text"].strip()) >= 10]

        if not valid:
            return []

        # Run classification in batch for speed
        texts = [c["text"] for c in valid]
        results = self.classifier(texts, self.labels, batch_size=8)

        # results is a list when input is a list
        if isinstance(results, dict):
            results = [results]

        engaging_label = self.labels[0]
        for chunk, result in zip(valid, results):
            idx = result["labels"].index(engaging_label)
            raw_score = result["scores"][idx]

            # Apply penalties
            penalty = self._compute_penalties(chunk)
            chunk["raw_score"] = raw_score
            chunk["penalty"] = penalty
            chunk["score"] = raw_score * penalty

        print("[Analyzer] Scoring complete.")
        return sorted(valid, key=lambda x: x["score"], reverse=True)
