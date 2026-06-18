"""
transcriber.py
--------------
Handles all Whisper-based transcription:
  - Full video transcription with word-level timestamps
  - Smart sentence-boundary-aware chunking
  - Word grouping for subtitle display
"""

import whisper
import warnings

warnings.filterwarnings("ignore")


class VideoTranscriber:
    def __init__(self, model_size="base"):
        print(f"[Transcriber] Loading Whisper model '{model_size}'...")
        self.model = whisper.load_model(model_size)
        print("[Transcriber] Model ready.")

    def transcribe(self, audio_path, word_timestamps=False):
        print(f"[Transcriber] Transcribing: {audio_path} (word_timestamps={word_timestamps})")
        result = self.model.transcribe(audio_path, word_timestamps=word_timestamps)
        return result["segments"]


def _get_all_words(segments):
    """Extract a flat list of word dicts from Whisper segments."""
    all_words = []
    for seg in segments:
        for w in seg.get("words", []):
            word_text = w.get("word") or w.get("text", "")
            all_words.append({
                "text": word_text.strip(),
                "start": w["start"],
                "end": w["end"],
            })
    return all_words





def smart_group_sentences(segments, min_duration=30.0, max_duration=60.0, max_silence=3.0):
    """
    Improved sentence-boundary-aware chunking using word-level timestamps.

    Key improvements over group_sentences():
    1. ALWAYS cuts at sentence boundaries (., ?, !) — never mid-sentence.
    2. Detects long pauses (> max_silence seconds) and forces a boundary there,
       which naturally splits around music breaks, intros, and ad segments.
    3. Uses word-level timestamps for precise boundary detection.

    Args:
        segments: Whisper segments WITH word-level timestamps (word_timestamps=True).
        min_duration: Minimum chunk duration in seconds.
        max_duration: Maximum chunk duration in seconds.
        max_silence: If a gap between consecutive words exceeds this, force a split.
    """
    all_words = _get_all_words(segments)

    if not all_words:
        # Fall back to segment-level grouping if no word data
        return group_sentences(segments, min_duration, max_duration)

    # Step 1: Split into sentences based on punctuation and silence gaps
    sentences = []
    current_sentence_words = []

    for i, word in enumerate(all_words):
        current_sentence_words.append(word)

        text = word["text"]
        is_sentence_end = text.rstrip().endswith((".", "?", "!", "..."))

        # Check for a long silence gap after this word
        has_long_pause = False
        if i + 1 < len(all_words):
            gap = all_words[i + 1]["start"] - word["end"]
            if gap > max_silence:
                has_long_pause = True

        if is_sentence_end or has_long_pause or i == len(all_words) - 1:
            if current_sentence_words:
                sentences.append({
                    "start": current_sentence_words[0]["start"],
                    "end": current_sentence_words[-1]["end"],
                    "text": " ".join(w["text"] for w in current_sentence_words),
                    "word_count": len(current_sentence_words),
                    "has_pause_after": has_long_pause,
                })
                current_sentence_words = []

    # Step 2: Group sentences into chunks respecting min/max duration
    chunks = []
    current_chunk_sentences = []
    chunk_start = None

    for sent in sentences:
        if chunk_start is None:
            chunk_start = sent["start"]

        current_chunk_sentences.append(sent)
        current_duration = sent["end"] - chunk_start

        # Check if we should close this chunk
        should_close = False

        # Close if we hit max duration
        if current_duration >= max_duration:
            should_close = True
        # Close if we've reached min duration and are at a sentence end
        elif current_duration >= min_duration:
            should_close = True
        # Close if there's a long pause after (music/intro break)
        elif sent.get("has_pause_after"):
            should_close = True

        if should_close and current_chunk_sentences:
            chunks.append({
                "start": chunk_start,
                "end": sent["end"],
                "text": " ".join(s["text"] for s in current_chunk_sentences),
                "word_count": sum(s["word_count"] for s in current_chunk_sentences),
                "duration": sent["end"] - chunk_start,
            })
            current_chunk_sentences = []
            chunk_start = None

    # Flush remaining
    if current_chunk_sentences:
        chunks.append({
            "start": chunk_start,
            "end": current_chunk_sentences[-1]["end"],
            "text": " ".join(s["text"] for s in current_chunk_sentences),
            "word_count": sum(s["word_count"] for s in current_chunk_sentences),
            "duration": current_chunk_sentences[-1]["end"] - chunk_start,
        })

    print(f"[Transcriber] Smart grouping: {len(sentences)} sentences → {len(chunks)} chunks")
    return chunks



