"""
Service for composing the final short-form video.

Uses segment_clip_map to place exactly the right verified clip under each
sentence of the voice-over. Clips are trimmed/looped to match the duration
of each segment so cuts happen precisely when the narrator moves to the next topic.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from moviepy.editor import (
    AudioFileClip,
    VideoFileClip,
    VideoClip,
    concatenate_videoclips,
)
from moviepy.audio.AudioClip import AudioClip, concatenate_audioclips

from prompt_services.models.generation_request import ScriptSegment, SubtitlePosition
from .base_service import BaseService

from video_utils import _render_karaoke_frame, _render_subtitle_frame, _load_font

logger = logging.getLogger(__name__)


class VideoComposerService(BaseService):
    """Assemble stock clips, audio, and subtitles into a final video."""

    WIDTH = 1080
    HEIGHT = 1920

    def __init__(self) -> None:
        super().__init__()

    def validate_config(self) -> None:
        pass

    def _load_clip(self, path: Path) -> Optional[VideoFileClip]:
        """Load and resize a clip to 9:16, returning None on failure."""
        try:
            clip = VideoFileClip(str(path))
            clip = clip.resize(newsize=(self.WIDTH, self.HEIGHT))
            return clip
        except Exception as e:
            self._logger.warning("Skipping unreadable clip %s: %s", path, e)
            return None

    def _fit_clip_to_duration(self, clip: VideoFileClip, duration: float) -> VideoFileClip:
        """Loop or trim a clip to exactly `duration` seconds."""
        # REL-4: Guard against zero-duration or corrupt clips
        if not clip.duration or clip.duration <= 0:
            self._logger.warning("Clip has zero/negative duration, returning as-is.")
            return clip
        if clip.duration < duration:
            loops = int(duration / clip.duration) + 1
            clip = concatenate_videoclips([clip] * loops, method="compose")
        return clip.subclip(0, duration)

    async def compose(
        self,
        video_paths: Optional[List[Path]],
        audio_path: Path,
        segments: List[ScriptSegment],
        subtitle_color: str,
        subtitle_font: str,
        subtitle_position: SubtitlePosition,
        output_dir: Path,
        word_timings: list = None,
        segment_clip_map: Dict[int, Path] = None,
        visual_descriptions: List[str] = None,
    ) -> Path:
        """
        Build the final .mp4.

        If segment_clip_map is provided, each segment gets its pre-assigned
        verified clip. Otherwise falls back to concatenating video_paths.
        """
        self._logger.info("Composing video (%d segments)…", len(segments))

        audio = AudioFileClip(str(audio_path))
        
        # Add 0.8s of explicit silence padding. ElevenLabs mp3s end exactly at the final 
        # syllable. Without explicit silence, the mp4 AAC encoder often creates a pop 
        # or abruptly cuts off the final sound.
        def _make_silence(t):
            return [0, 0]
            
        silence = AudioClip(_make_silence, duration=0.8)
        audio = concatenate_audioclips([audio, silence])
        total_duration = audio.duration

        # ── 1. Build the video timeline ───────────────────────────────
        if segment_clip_map:
            # NEW: Each segment gets its own matched clip
            timeline_clips = []
            loaded_cache: Dict[str, VideoFileClip] = {}

            for seg_idx, seg in enumerate(segments):
                clip_path = segment_clip_map.get(seg_idx)

                # Calculate segment duration from timing or fall back to even split
                seg_start = seg.start_time if hasattr(seg, 'start_time') else seg['start_time']
                seg_end = seg.end_time if hasattr(seg, 'end_time') else seg['end_time']
                seg_dur = max(0.5, seg_end - seg_start)

                if clip_path is None:
                    # No clip for this segment — use last available
                    if timeline_clips:
                        self._logger.warning("No clip for segment %d, extending previous.", seg_idx)
                        prev = timeline_clips[-1]
                        timeline_clips.append(self._fit_clip_to_duration(prev, seg_dur))
                    continue

                clip_key = str(clip_path)
                if clip_key not in loaded_cache:
                    clip = self._load_clip(clip_path)
                    if clip is None:
                        continue
                    loaded_cache[clip_key] = clip

                base_clip = loaded_cache[clip_key]
                piece = self._fit_clip_to_duration(base_clip, seg_dur)
                timeline_clips.append(piece)

            if not timeline_clips:
                raise RuntimeError("No clips could be assembled for the timeline.")

            concat = concatenate_videoclips(timeline_clips, method="compose")

            # Cleanup loaded clips
            def _cleanup():
                for c in loaded_cache.values():
                    try:
                        c.close()
                    except Exception:
                        pass

        else:
            # Fallback: concatenate all video_paths
            if not video_paths:
                raise RuntimeError("No video clips or segment_clip_map provided.")

            clips = [c for c in (self._load_clip(p) for p in video_paths) if c is not None]
            if not clips:
                raise RuntimeError("No video clips available for composition.")
            concat = concatenate_videoclips(clips, method="compose")

            def _cleanup():
                for c in clips:
                    try:
                        c.close()
                    except Exception:
                        pass

        # Ensure we cover the full audio duration by looping the whole concat
        if concat.duration < total_duration:
            loops_needed = int(total_duration / concat.duration) + 1
            concat = concatenate_videoclips([concat] * loops_needed, method="compose")

        concat = concat.subclip(0, total_duration)

        # ── 2. Subtitle Renderer ──────────────────────────────────────
        font_size = int(self.WIDTH * 0.085)
        font = _load_font(font_size)

        original_make_frame = concat.make_frame
        use_karaoke = word_timings is not None and len(word_timings) > 0

        if use_karaoke:
            self._logger.info("Using karaoke subtitles (%d word timings).", len(word_timings))

            from video_utils import get_subtitle_color
            highlight = get_subtitle_color(subtitle_color)
            
            # Position passed from UI (e.g., "Top", "Center", "Bottom")
            pos_str = getattr(subtitle_position, "value", str(subtitle_position))

            def make_frame_with_subtitles(t: float) -> np.ndarray:
                frame = original_make_frame(t)
                return _render_karaoke_frame(
                    frame, t, word_timings, font, self.WIDTH, self.HEIGHT,
                    chunk_size=3,
                    highlight_color=highlight,
                    position=pos_str
                )
        else:
            self._logger.info("Using segment-level subtitles (%d segments).", len(segments))
            
            pos_str = getattr(subtitle_position, "value", str(subtitle_position))

            def get_text_at(t: float) -> str:
                for seg in segments:
                    s = seg.start_time if hasattr(seg, 'start_time') else seg['start_time']
                    e = seg.end_time if hasattr(seg, 'end_time') else seg['end_time']
                    txt = seg.text if hasattr(seg, 'text') else seg['text']
                    if s <= t <= e:
                        return txt
                return ""

            def make_frame_with_subtitles(t: float) -> np.ndarray:
                frame = original_make_frame(t)
                text = get_text_at(t)
                if not text:
                    return frame
                return _render_subtitle_frame(
                    frame, text, font, self.WIDTH, self.HEIGHT,
                    position=pos_str
                )

        subtitled = VideoClip(make_frame_with_subtitles, duration=total_duration)
        subtitled = subtitled.set_audio(audio)
        subtitled.fps = concat.fps if concat.fps and concat.fps > 0 else 30

        # ── 3. Audio Artifact Fix ─────────────────────────────────────
        # Strip the final 50ms to prevent the AAC encoder from creating a pop/click
        if subtitled.duration > 0.1:
            subtitled = subtitled.subclip(0, subtitled.duration - 0.05)

        # ── 4. Export ─────────────────────────────────────────────────
        out_path = output_dir / "final.mp4"
        try:
            subtitled.write_videofile(
                str(out_path),
                fps=30,
                codec="libx264",
                audio_codec="aac",
                threads=4,
                logger=None,
            )
        finally:
            # RES-3: Always cleanup resources even if export fails
            audio.close()
            subtitled.close()
            concat.close()
            _cleanup()

        self._logger.info("Video composed → %s", out_path)
        return out_path
