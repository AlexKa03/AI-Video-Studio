"""Service for ElevenLabs text-to-speech synthesis with word-level timestamps."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import List, NamedTuple

import httpx

from prompt_services.config.api_keys import ApiKeys
from .base_service import BaseService


class WordTiming(NamedTuple):
    """A single word with its start and end time in seconds."""
    word: str
    start: float
    end: float


class ElevenLabsService(BaseService):
    """Synthesise speech from a script using the ElevenLabs API."""

    BASE_URL = "https://api.elevenlabs.io/v1"

    def __init__(self) -> None:
        super().__init__()
        self._headers = {
            "xi-api-key": ApiKeys.ELEVENLABS_API_KEY,
            "Content-Type": "application/json",
        }

    def validate_config(self) -> None:
        if not ApiKeys.ELEVENLABS_API_KEY:
            raise EnvironmentError("ELEVENLABS_API_KEY is not set")

    async def synthesize(
        self, script_text: str, voice_id: str, output_dir: Path
    ) -> Path:
        """
        Convert *script_text* to speech using *voice_id*.
        Returns the path to the saved .mp3 file inside *output_dir*.
        (Legacy method - no word timings.)
        """
        resolved_id = ApiKeys.resolve_voice_id(voice_id)
        self._logger.info("Synthesising audio with voice '%s' …", resolved_id)

        url = f"{self.BASE_URL}/text-to-speech/{resolved_id}"
        payload = {
            "text": script_text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            },
        }

        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(url, json=payload, headers=self._headers)
            response.raise_for_status()

        out_path = output_dir / "voiceover.mp3"
        out_path.write_bytes(response.content)
        self._logger.info("Audio saved to %s", out_path)
        return out_path

    async def synthesize_with_timestamps(
        self, script_text: str, voice_id: str, output_dir: Path
    ) -> tuple:
        """
        Convert *script_text* to speech AND get word-level timestamps.

        Uses the /with-timestamps endpoint which returns:
        - audio_base64: base64-encoded MP3
        - alignment: character-level timing data

        Returns (audio_path, word_timings: List[WordTiming]).
        """
        resolved_id = ApiKeys.resolve_voice_id(voice_id)
        self._logger.info(
            "Synthesising audio WITH timestamps, voice '%s' …", resolved_id
        )

        url = f"{self.BASE_URL}/text-to-speech/{resolved_id}/with-timestamps"
        payload = {
            "text": script_text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            },
        }

        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(url, json=payload, headers=self._headers)
            response.raise_for_status()

        data = response.json()

        # Decode and save the audio
        audio_bytes = base64.b64decode(data["audio_base64"])
        out_path = output_dir / "voiceover.mp3"
        out_path.write_bytes(audio_bytes)
        self._logger.info("Audio saved to %s (%d bytes)", out_path, len(audio_bytes))

        # Parse alignment data into word timings
        word_timings = self._parse_alignment(
            data.get("alignment") or data.get("normalized_alignment", {}),
            script_text,
        )

        self._logger.info("Extracted %d word timings.", len(word_timings))
        return out_path, word_timings

    def _parse_alignment(self, alignment: dict, original_text: str) -> List[WordTiming]:
        """
        Parse ElevenLabs alignment data into word-level timings.

        The alignment object contains:
        - characters: list of characters
        - character_start_times_seconds: list of start times
        - character_end_times_seconds: list of end times

        We reconstruct word boundaries from character data.
        """
        if not alignment:
            self._logger.warning("No alignment data received, falling back to even spacing.")
            return self._fallback_word_timings(original_text)

        chars = alignment.get("characters", [])
        starts = alignment.get("character_start_times_seconds", [])
        ends = alignment.get("character_end_times_seconds", [])

        if not chars or len(chars) != len(starts):
            self._logger.warning("Malformed alignment data, using fallback.")
            return self._fallback_word_timings(original_text)

        # Build words from character data
        word_timings: List[WordTiming] = []
        current_word = ""
        word_start = None

        for i, (char, start, end) in enumerate(zip(chars, starts, ends)):
            if char == " " or char == "\n":
                if current_word.strip():
                    word_timings.append(WordTiming(
                        word=current_word.strip(),
                        start=word_start,
                        end=ends[i - 1] if i > 0 else end,
                    ))
                current_word = ""
                word_start = None
            else:
                if word_start is None:
                    word_start = start
                current_word += char

        # Flush the last word
        if current_word.strip() and word_start is not None:
            word_timings.append(WordTiming(
                word=current_word.strip(),
                start=word_start,
                end=ends[-1] if ends else word_start + 0.3,
            ))

        return word_timings

    def _fallback_word_timings(self, text: str, total_duration: float = 30.0) -> List[WordTiming]:
        """Even spacing fallback when API doesn't return alignment."""
        words = text.split()
        if not words:
            return []
        dur_per_word = total_duration / len(words)
        return [
            WordTiming(word=w, start=i * dur_per_word, end=(i + 1) * dur_per_word)
            for i, w in enumerate(words)
        ]
