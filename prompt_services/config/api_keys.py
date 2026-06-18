"""
Centralized API key configuration.

ALL external API keys are loaded here from environment variables.
No other file in the project should reference API keys directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
_env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_env_path)


class ApiKeys:
    """Single source of truth for every external API credential."""

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ELEVENLABS_API_KEY: str = os.getenv("ELEVENLABS_API_KEY", "")
    PEXELS_API_KEY: str = os.getenv("PEXELS_API_KEY", "")
    PIXABAY_API_KEY: str = os.getenv("PIXABAY_API_KEY", "")

    # ── Preset ElevenLabs voices ─────────────────────────────────
    PRESET_VOICES: dict = {
        "rachel": {
            "id": "21m00Tcm4TlvDq8ikWAM",
            "name": "Rachel",
            "description": "Calm, narrative",
        },
        "drew": {
            "id": "29vD33N1CtxCmqQRPOHJ",
            "name": "Drew",
            "description": "Confident, deep",
        },
        "clyde": {
            "id": "2EiwWnXFnvU5JabPnv8n",
            "name": "Clyde",
            "description": "Warm, friendly",
        },
        "dave": {
            "id": "CYw3kZ02Hs0563khs1Fj",
            "name": "Dave",
            "description": "Energetic, upbeat",
        },
        "fin": {
            "id": "D38z5RcWu1voky8WS1ja",
            "name": "Fin",
            "description": "Professional, clear",
        },
    }

    @classmethod
    def validate(cls) -> list:
        """Return a list of missing key names (empty if all present)."""
        missing: list = []
        for attr in ("OPENAI_API_KEY", "ELEVENLABS_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
            if not getattr(cls, attr):
                missing.append(attr)
        return missing

    @classmethod
    def resolve_voice_id(cls, voice_key: str) -> str:
        """
        Resolve a voice selection to an ElevenLabs voice ID.

        Accepts either a preset key (e.g. 'rachel') or a raw voice ID.
        """
        preset = cls.PRESET_VOICES.get(voice_key.lower())
        if preset:
            return preset["id"]
        # Treat the value as a custom ElevenLabs voice ID
        return voice_key
