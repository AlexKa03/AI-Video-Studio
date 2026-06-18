"""Pydantic data-transfer objects for the generation pipeline."""

from __future__ import annotations
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, model_validator


class SubtitlePosition(str, Enum):
    TOP = "top"
    CENTER = "center"
    BOTTOM = "bottom"


class SubtitleFont(str, Enum):
    MONTSERRAT = "Montserrat"
    ROBOTO = "Roboto"
    POPPINS = "Poppins"
    OSWALD = "Oswald"
    PLAYFAIR = "Playfair-Display"


class GenerationRequest(BaseModel):
    """Incoming request from the frontend."""

    prompt: str = Field(..., min_length=1, max_length=5000)
    negative_prompt: Optional[str] = Field(default=None, max_length=2000)
    min_duration: int = Field(..., ge=20, le=85, description="Minimum video length in seconds")
    max_duration: int = Field(..., ge=20, le=85, description="Maximum video length in seconds")
    subtitle_color: str = Field(..., pattern=r"^#[0-9a-fA-F]{6}$")
    subtitle_font: SubtitleFont
    subtitle_position: SubtitlePosition
    voice_id: str = Field(..., min_length=1, description="Preset key or custom ElevenLabs voice ID")
    ai_model: str = Field(default="gpt-4o-mini", description="AI model key for script generation")

    @model_validator(mode="after")
    def validate_duration_range(self) -> GenerationRequest:
        if self.min_duration > self.max_duration:
            raise ValueError("min_duration must be ≤ max_duration")
        return self


class ScriptSegment(BaseModel):
    """A single timed segment of the generated script."""

    text: str
    start_time: float  # seconds
    end_time: float    # seconds
    anchor_keyword: str = ""   # The ONE primary visual subject for this sentence
    visual_description: str = ""  # Literal description of what to show


class GenerationResult(BaseModel):
    """Final result returned to the frontend."""

    video_filename: str
    duration: float
