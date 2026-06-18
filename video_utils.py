"""
video_utils.py
--------------
Handles all video processing:
  - Audio extraction
  - Clip slicing
  - 9:16 cropping
  - Pillow-based subtitle rendering (no ImageMagick dependency for text)
"""

import os
import numpy as np
import cv2
from moviepy.editor import VideoFileClip, VideoClip, CompositeVideoClip
from moviepy.video.fx.crop import crop as moviepy_crop
from PIL import Image, ImageDraw, ImageFont

def get_subtitle_color(color_name: str) -> tuple:
    """Map string color names to RGBA tuples for subtitle rendering."""
    color_map = {
        "Yellow": (255, 255, 0, 255),
        "Green": (0, 200, 0, 255),
        "Lime": (50, 255, 50, 255),
        "Red": (255, 50, 50, 255),
        "Blue": (50, 100, 255, 255),
        "Cyan": (0, 255, 255, 255)
    }
    return color_map.get(color_name, (255, 255, 0, 255))


# ── Font setup ────────────────────────────────────────────────────────────────
# Use a bold system font that ImageMagick-free Pillow can load directly.
# We prefer ArialHB (Apple bold) → ArialUnicode → fallback to Pillow default.
_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/ArialHB.ttc",
    "/Library/Fonts/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    # Last resort: Pillow's built-in bitmap font (always available, no TTF needed)
    return ImageFont.load_default()


# ── Public helpers ────────────────────────────────────────────────────────────

def get_video_duration(video_path: str) -> float:
    """Return the duration of a video file in seconds."""
    clip = VideoFileClip(video_path)
    dur = clip.duration
    clip.close()
    return dur


def extract_audio(video_path: str, output_audio_path: str) -> None:
    print(f"[VideoUtils] Extracting audio → {output_audio_path}")
    clip = VideoFileClip(video_path)
    if clip.audio is None:
        clip.close()
        raise RuntimeError(f"Video has no audio track: {video_path}")
    clip.audio.write_audiofile(output_audio_path, logger=None)
    clip.close()


def extract_clip(input_video: str, start_time: float, end_time: float, output_path: str) -> None:
    clip = VideoFileClip(input_video).subclip(start_time, end_time)
    clip.write_videofile(output_path, codec="libx264", audio_codec="aac", logger=None)
    clip.close()


def _crop_to_vertical(clip: VideoFileClip) -> VideoFileClip:
    """Center-crop a clip to 9:16 aspect ratio."""
    w, h = clip.size
    target_w = int(h * 9 / 16)

    if target_w <= w:
        # Standard landscape → crop sides
        x_center = w / 2
        cropped = moviepy_crop(clip, width=target_w, height=h, x_center=x_center, y_center=h / 2)
    else:
        # Already narrower than 9:16 → crop top/bottom
        target_h = int(w * 16 / 9)
        cropped = moviepy_crop(clip, width=w, height=target_h, x_center=w / 2, y_center=h / 2)

    return cropped


def _render_subtitle_frame(
    frame: np.ndarray,
    text: str,
    font: ImageFont.FreeTypeFont,
    frame_w: int,
    frame_h: int,
    position: str = "Center",
) -> np.ndarray:
    """
    Draws multi-word subtitle text centred in the frame using Pillow.
    Returns an RGBA numpy array (same shape as input frame but with alpha).
    """
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Wrap long text
    max_chars_per_line = max(1, frame_w // (font.size // 2 + 4))
    words = text.split()
    lines, line = [], []
    for word in words:
        if sum(len(w) for w in line) + len(line) + len(word) > max_chars_per_line:
            if line:
                lines.append(" ".join(line))
            line = [word]
        else:
            line.append(word)
    if line:
        lines.append(" ".join(line))
    full_text = "\n".join(lines)

    # Measure total text block
    bbox = draw.multiline_textbbox((0, 0), full_text, font=font, align="center")
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    # Compute vertical position based on 'position' argument
    position = position.lower()
    x = (frame_w - text_w) / 2
    if position == "top":
        y = frame_h * 0.15
    elif position == "bottom":
        y = (frame_h * 0.85) - text_h
    else:
        # Default Center
        y = (frame_h - text_h) / 2

    # Shadow / outline for readability
    shadow_offset = max(2, font.size // 20)
    for dx in range(-shadow_offset, shadow_offset + 1):
        for dy in range(-shadow_offset, shadow_offset + 1):
            if dx == 0 and dy == 0:
                continue
            draw.multiline_text(
                (x + dx, y + dy),
                full_text,
                font=font,
                fill=(0, 0, 0, 200),
                align="center",
            )

    # Main white text
    draw.multiline_text((x, y), full_text, font=font, fill=(255, 255, 255, 255), align="center")

    composited = Image.alpha_composite(img, overlay).convert("RGB")
    return np.array(composited)


def _render_karaoke_frame(
    frame: np.ndarray,
    current_time: float,
    word_timings: list,
    font: ImageFont.FreeTypeFont,
    frame_w: int,
    frame_h: int,
    chunk_size: int = 3,
    highlight_color: tuple = (255, 255, 0, 255),   # Yellow
    normal_color: tuple = (255, 255, 255, 255),     # White
    position: str = "Center",
) -> np.ndarray:
    """
    Draws karaoke-style subtitles using FIXED CHUNKS of words.

    Words are grouped into fixed chunks of `chunk_size`. A chunk stays on screen
    until all its words have been spoken, then the next chunk appears.
    The currently-spoken word within the chunk is highlighted in yellow.

    This avoids the sliding-window bug where the highlight is always centered.
    """
    # ── Helper to extract fields from word timing objects ──────────
    def _word(wt):
        return wt.word if hasattr(wt, 'word') else wt.get('word', wt.get('text', ''))

    def _start(wt):
        return wt.start if hasattr(wt, 'start') else wt['start']

    def _end(wt):
        return wt.end if hasattr(wt, 'end') else wt['end']

    # ── Find which CHUNK we're in, then which word is active ────────
    # First, build chunk boundaries (start of first word → end of last word)
    num_chunks = (len(word_timings) + chunk_size - 1) // chunk_size

    active_chunk_idx = None
    for ci in range(num_chunks):
        cs = ci * chunk_size
        ce = min(len(word_timings), cs + chunk_size)
        chunk_first_start = _start(word_timings[cs])
        chunk_last_end = _end(word_timings[ce - 1])

        if chunk_first_start <= current_time <= chunk_last_end:
            active_chunk_idx = ci
            break

    # If we're in a gap BETWEEN chunks, show the previous chunk
    if active_chunk_idx is None:
        for ci in range(num_chunks):
            cs = ci * chunk_size
            ce = min(len(word_timings), cs + chunk_size)
            chunk_last_end = _end(word_timings[ce - 1])
            # Next chunk start
            if ce < len(word_timings):
                next_start = _start(word_timings[ce])
                if chunk_last_end <= current_time <= next_start:
                    active_chunk_idx = ci
                    break

    if active_chunk_idx is None:
        # Check if we're before the first word or after the last
        if word_timings and current_time < _start(word_timings[0]):
            return frame
        if word_timings and current_time > _end(word_timings[-1]):
            return frame
        return frame

    chunk_start = active_chunk_idx * chunk_size
    chunk_end = min(len(word_timings), chunk_start + chunk_size)
    chunk_words = word_timings[chunk_start:chunk_end]

    # Determine which word within the chunk is active (closest match)
    current_idx = None
    for i, wt in enumerate(chunk_words):
        if _start(wt) <= current_time <= _end(wt):
            current_idx = chunk_start + i
            break

    # If between words in the chunk, highlight the most recent one spoken
    if current_idx is None:
        for i in range(len(chunk_words) - 1, -1, -1):
            if current_time >= _start(chunk_words[i]):
                current_idx = chunk_start + i
                break
        if current_idx is None:
            current_idx = chunk_start  # Default to first word

    # ── Build text and determine which word to highlight ──────────
    pieces = []
    for i, wt in enumerate(chunk_words):
        global_idx = chunk_start + i
        is_active = (global_idx == current_idx)
        pieces.append((_word(wt), is_active))

    # ── Calculate font size that fits the screen with padding ─────
    padding_x = int(frame_w * 0.10)  # 10% padding on each side
    max_text_w = frame_w - (2 * padding_x)

    # Use the provided font, but check if text fits. If not, shrink.
    working_font = font
    total_text = " ".join(p[0] for p in pieces)

    # Temporary draw surface to measure text
    tmp_img = Image.new("RGBA", (1, 1))
    tmp_draw = ImageDraw.Draw(tmp_img)
    bbox = tmp_draw.textbbox((0, 0), total_text, font=working_font)
    text_w = bbox[2] - bbox[0]

    # Shrink font if needed
    if text_w > max_text_w and text_w > 0:
        scale = max_text_w / text_w
        new_size = max(16, int(working_font.size * scale))
        working_font = _load_font(new_size)
        bbox = tmp_draw.textbbox((0, 0), total_text, font=working_font)
        text_w = bbox[2] - bbox[0]

    text_h = bbox[3] - bbox[1]

    # ── Draw onto frame ───────────────────────────────────────────
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Center horizontally and position vertically
    position = position.lower()
    x_start = (frame_w - text_w) / 2
    if position == "top":
        y = frame_h * 0.15
    elif position == "bottom":
        y = (frame_h * 0.85) - text_h
    else:
        # Default Center
        y = (frame_h - text_h) / 2

    # Draw shadow/outline for readability
    shadow_offset = max(2, working_font.size // 20)
    for dx in range(-shadow_offset, shadow_offset + 1):
        for dy in range(-shadow_offset, shadow_offset + 1):
            if dx == 0 and dy == 0:
                continue
            draw.text(
                (x_start + dx, y + dy),
                total_text,
                font=working_font,
                fill=(0, 0, 0, 200),
            )

    # Draw each word with the correct color
    x_cursor = x_start
    for word, is_active in pieces:
        color = highlight_color if is_active else normal_color
        draw.text((x_cursor, y), word, font=working_font, fill=color)
        # Advance cursor by the width of "word "
        word_bbox = draw.textbbox((0, 0), word + " ", font=working_font)
        x_cursor += word_bbox[2] - word_bbox[0]

    composited = Image.alpha_composite(img, overlay).convert("RGB")
    return np.array(composited)


def process_and_subtitle_clip(
    input_video: str,
    output_video: str,
    word_chunks: list,
    camera_mode: str = "center",
    speaker_timeline: list = None,
    position: str = "Center",
    highlight_color: tuple = (255, 255, 0, 255),
) -> None:
    """
    1. Loads the clip.
    2. Crops to 9:16 based on camera_mode:
       - "center": standard center crop
       - "follow": crop follows the active speaker
       - "split": split-screen showing both speakers
    3. Burns Pillow-rendered subtitles directly onto each frame.
    4. Exports with libx264 + aac.
    """
    print(f"[VideoUtils] Processing → {output_video} (camera_mode={camera_mode})")
    clip = VideoFileClip(input_video)
    orig_w, orig_h = clip.size
    font_size = max(24, int((orig_h * 9 / 16) * 0.085))
    font = _load_font(font_size)

    # cv2 is needed for split-mode panel resizing
    import cv2

    # We no longer need the get_text_at() block since karaoke subtitle
    # loops over all words and displays chunks itself.

    if camera_mode == "follow" and speaker_timeline:
        # ── MODE A: Follow the active speaker ────────────────────────
        # speaker_timeline is list[int]: one value per frame (0=left, 1=right, -1=none)
        target_w = int(orig_h * 9 / 16)
        if target_w > orig_w:
            target_h = int(orig_w * 16 / 9)
            target_w = orig_w
        else:
            target_h = orig_h

        smooth_cx = orig_w / 2  # Start centered
        alpha = 0.08  # Smoothing factor

        def make_frame(t: float) -> np.ndarray:
            nonlocal smooth_cx
            frame = clip.get_frame(t)
            h, w = frame.shape[:2]

            # Convert time to frame index
            frame_idx = int(t * clip.fps) if clip.fps else 0
            frame_idx = min(frame_idx, len(speaker_timeline) - 1) if speaker_timeline else 0

            # speaker_timeline items are now tuples: (active_idx, face_xc)
            active_info = speaker_timeline[frame_idx] if 0 <= frame_idx < len(speaker_timeline) else (-1, 0.5)
            if isinstance(active_info, tuple):
                active_idx, face_xc = active_info
            else:
                active_idx, face_xc = active_info, 0.5

            if active_idx != -1:
                target_cx = w * face_xc
            else:
                target_cx = w / 2  # Center

            smooth_cx = smooth_cx + alpha * (target_cx - smooth_cx)

            # Compute crop window
            half_w = target_w // 2
            cx = int(smooth_cx)
            x1 = max(0, cx - half_w)
            x2 = x1 + target_w
            if x2 > w:
                x2 = w
                x1 = x2 - target_w

            y1 = max(0, (h - target_h) // 2)
            y2 = y1 + target_h

            cropped_frame = frame[y1:y2, x1:x2]

            # Add Karaoke Subtitles
            ch, cw = cropped_frame.shape[:2]
            cropped_frame = _render_karaoke_frame(
                cropped_frame, t, word_chunks, font, cw, ch,
                highlight_color=highlight_color,
                position=position
            )

            return cropped_frame

        out_clip = VideoClip(make_frame, duration=clip.duration)
        out_clip = out_clip.set_audio(clip.audio)
        out_clip.fps = clip.fps

    elif camera_mode == "split" and speaker_timeline:
        # ── MODE B: Split view (top speaker + bottom speaker) ────────
        # speaker_timeline is list[int]: 0=left, 1=right, -1=none
        target_w = int(orig_h * 9 / 16)
        if target_w > orig_w:
            target_w = orig_w

        out_w = target_w
        out_h = int(target_w * 16 / 9)
        half_h = out_h // 2

        def make_frame(t: float) -> np.ndarray:
            frame = clip.get_frame(t)
            h, w = frame.shape[:2]

            frame_idx = int(t * clip.fps) if clip.fps else 0
            frame_idx = min(frame_idx, len(speaker_timeline) - 1) if speaker_timeline else 0
            active_info = speaker_timeline[frame_idx] if 0 <= frame_idx < len(speaker_timeline) else (-1, 0.5)
            active = active_info[0] if isinstance(active_info, tuple) else active_info

            # Crop left third and right third as the two speaker panels
            third_w = w // 3
            left_region = frame[:, :third_w + third_w // 2]
            right_region = frame[:, w - third_w - third_w // 2:]

            # Resize both to panel size
            panel_top = cv2.resize(left_region, (out_w, half_h))
            panel_bot = cv2.resize(right_region, (out_w, half_h))

            split_frame = np.vstack([panel_top, panel_bot])

            # Highlight active speaker with yellow border
            border = 4
            if active == 0:
                split_frame[0:border, :] = [255, 255, 0]
                split_frame[half_h - border:half_h, :] = [255, 255, 0]
            elif active == 1:
                split_frame[half_h:half_h + border, :] = [255, 255, 0]
                split_frame[out_h - border:out_h, :] = [255, 255, 0]

            # Divider line
            split_frame[half_h - 1:half_h + 1, :] = [40, 40, 40]

            # Add Karaoke Subtitles
            ch, cw = split_frame.shape[:2]
            split_frame = _render_karaoke_frame(
                split_frame, t, word_chunks, font, cw, ch,
                highlight_color=highlight_color,
                position=position
            )

            return split_frame

        out_clip = VideoClip(make_frame, duration=clip.duration)
        out_clip = out_clip.set_audio(clip.audio)
        out_clip.fps = clip.fps

    else:
        # ── DEFAULT: Center crop ──────────────────────────────────────
        cropped = _crop_to_vertical(clip)
        cw, ch = cropped.size

        def make_frame(t: float) -> np.ndarray:
            frame = cropped.get_frame(t)
            # Add Karaoke Subtitles
            return _render_karaoke_frame(
                frame, t, word_chunks, font, cw, ch,
                highlight_color=highlight_color,
                position=position
            )

        out_clip = VideoClip(make_frame, duration=cropped.duration)
        out_clip = out_clip.set_audio(cropped.audio)
        out_clip.fps = cropped.fps

    out_clip.write_videofile(
        output_video,
        codec="libx264",
        audio_codec="aac",
        logger=None,
        threads=4,
        ffmpeg_params=["-crf", "20"],
    )

    out_clip.close()
    clip.close()
    print(f"[VideoUtils] Done: {output_video}")

