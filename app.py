"""
AI Video Studio v2 — Unified Gradio Application
================================================
Tab 1: Long to Short — smart clip extraction with speaker tracking
Tab 2: Prompt to Short — AI-generated shorts with karaoke subtitles
"""

import os
import sys
import shutil
import time
import uuid
import asyncio
from pathlib import Path

# Suppress noisy MediaPipe telemetry (clearcut_uploader spam)
os.environ.setdefault("GLOG_minloglevel", "2")

import httpx
import gradio as gr

# Setup paths
ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "output_shorts"
OUTPUT_DIR.mkdir(exist_ok=True)

# Create organized subdirectories
LONG2SHORT_DIR = OUTPUT_DIR / "long2short"
LONG2SHORT_DIR.mkdir(exist_ok=True)
PROMPT2SHORT_DIR = OUTPUT_DIR / "prompt2short"
PROMPT2SHORT_DIR.mkdir(exist_ok=True)

# ── REL-1: Cleanup old jobs older than 24 hours at startup ────────────
_MAX_JOB_AGE_HOURS = 24
def _cleanup_old_jobs():
    """Remove job directories older than _MAX_JOB_AGE_HOURS to prevent disk exhaustion."""
    cutoff = time.time() - (_MAX_JOB_AGE_HOURS * 3600)
    removed = 0
    for parent in [LONG2SHORT_DIR, PROMPT2SHORT_DIR]:
        for d in parent.iterdir():
            if d.is_dir():
                try:
                    if d.stat().st_mtime < cutoff:
                        shutil.rmtree(d)
                        removed += 1
                except Exception:
                    pass
    if removed:
        print(f"[Cleanup] Removed {removed} job(s) older than {_MAX_JOB_AGE_HOURS}h.")

_cleanup_old_jobs()

# ── LONG TO SHORT IMPORTS ────────────────────────────────────
from transcriber import VideoTranscriber, smart_group_sentences
from analyzer import EngagementAnalyzer
from video_utils import (
    extract_audio, extract_clip, get_video_duration,
    process_and_subtitle_clip,
)

# ── PROMPT TO SHORT IMPORTS ──────────────────────────────────
from prompt_services.models.generation_request import GenerationRequest, SubtitlePosition, SubtitleFont
from prompt_services.chatgpt_service import ChatGPTService, AI_MODELS
from prompt_services.elevenlabs_service import ElevenLabsService
from prompt_services.pexels_service import PexelsService
from prompt_services.pixabay_service import PixabayService
from prompt_services.video_composer import VideoComposerService
from prompt_services.config.api_keys import ApiKeys

# Recheck keys
missing_keys = ApiKeys.validate()
if missing_keys:
    print(f"Warning: Missing API keys in .env: {', '.join(missing_keys)}")


# ══════════════════════════════════════════════════════════════
# LONG TO SHORT PIPELINE
# ══════════════════════════════════════════════════════════════

def process_long_to_short(video_path, top_n, whisper_model, camera_mode, sub_pos, sub_color):
    """Generator function to track Long to Short progress in Gradio."""
    if not video_path:
        yield "Error: No video provided.", None
        return

    try:
        yield from _process_long_to_short_inner(video_path, top_n, whisper_model, camera_mode, sub_pos, sub_color)
    except Exception as e:
        import traceback
        traceback.print_exc()
        yield f"⚠️ Pipeline Failed: {str(e)}", None


def _process_long_to_short_inner(video_path, top_n, whisper_model, camera_mode, sub_pos, sub_color):
    """Inner implementation wrapped by error handler."""

    job_id = uuid.uuid4().hex[:6]
    job_dir = LONG2SHORT_DIR / f"long_{job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = job_dir / "temp"
    temp_dir.mkdir(exist_ok=True)

    yield "Extracting audio from the video...", None

    full_audio = str(temp_dir / "full_audio.wav")
    extract_audio(video_path, full_audio)
    total_duration = get_video_duration(video_path)

    yield f"Transcribing using Whisper ({whisper_model}) with word timestamps...", None
    transcriber = VideoTranscriber(model_size=whisper_model)
    # Use word_timestamps=True from the FIRST pass for smart chunking
    segments = transcriber.transcribe(full_audio, word_timestamps=True)

    yield "Smart-chunking at sentence boundaries (detecting pauses)...", None
    chunks = smart_group_sentences(segments, min_duration=30.0, max_duration=120.0, max_silence=3.0)

    if not chunks:
        yield "Error: Video too short or silent to group chunks.", None
        return

    yield f"Analyzing {len(chunks)} chunks for engagement (with intro/silence penalties)...", None
    analyzer = EngagementAnalyzer()
    scored_chunks = analyzer.analyze_chunks(chunks)

    top_clips = scored_chunks[: int(top_n)]

    yield f"Found top {len(top_clips)} clips! Starting video composition...", None

    # If speaker tracking mode selected, analyze the full video for faces
    speaker_timeline = None
    if camera_mode in ("follow", "split"):
        yield "Detecting speakers with MediaPipe Face Mesh...", None
        from speaker_tracker import SpeakerTracker
        tracker = SpeakerTracker(sample_fps=5.0)
        try:
            speaker_timeline = tracker.process_video(video_path)
        finally:
            tracker.close()  # RES-2: Always release FaceLandmarker resources
        yield f"Speaker analysis complete ({len(speaker_timeline)} frames analyzed).", None

    # Pre-compute source video fps once (needed for speaker timeline slicing)
    src_fps = 30.0
    if speaker_timeline:
        from moviepy.editor import VideoFileClip as _VFC
        _probe = _VFC(video_path)
        src_fps = _probe.fps or 30.0
        _probe.close()

    final_outputs = []
    
    from video_utils import get_subtitle_color
    highlight = get_subtitle_color(sub_color)

    for i, clip_info in enumerate(top_clips):
        start_t = clip_info["start"]
        end_t = clip_info["end"]

        yield f"Processing Clip {i + 1}/{len(top_clips)}: Extracting clip...", None

        pad_start = max(0.0, start_t - 0.5)
        pad_end = min(total_duration, end_t + 0.5)

        out_clip_path = str(temp_dir / f"clip_{i}.mp4")
        out_audio_path = str(temp_dir / f"clip_{i}.wav")
        final_out_path = str(job_dir / f"short_{i + 1}.mp4")

        extract_clip(video_path, pad_start, pad_end, out_clip_path)
        extract_audio(out_clip_path, out_audio_path)

        yield f"Processing Clip {i + 1}/{len(top_clips)}: Re-transcribing for precise subtitles...", None
        clip_segments = transcriber.transcribe(out_audio_path, word_timestamps=True)
        from transcriber import _get_all_words
        word_timings = _get_all_words(clip_segments)

        # Get the relevant portion of speaker timeline for this clip
        clip_speaker_timeline = None
        if speaker_timeline and camera_mode in ("follow", "split"):
            frame_start = int(pad_start * src_fps)
            frame_end = int(pad_end * src_fps)
            clip_speaker_timeline = speaker_timeline[frame_start:frame_end]

        yield f"Processing Clip {i + 1}/{len(top_clips)}: Cropping + subtitles ({camera_mode} mode)...", None
        process_and_subtitle_clip(
            out_clip_path, final_out_path, word_timings,
            camera_mode=camera_mode,
            speaker_timeline=clip_speaker_timeline,
            position=sub_pos,
            highlight_color=highlight,
        )

        final_outputs.append(final_out_path)
        yield f"Completed {i + 1}/{len(top_clips)} clips...", final_outputs

    yield "🎉 All done! Your shorts are ready.", final_outputs


# ══════════════════════════════════════════════════════════════
# PROMPT TO SHORT PIPELINE
# ══════════════════════════════════════════════════════════════

async def process_prompt_to_short(
    prompt, negative_prompt, min_dur, max_dur, voice_key, custom_voice_id, ai_model_key, 
    sub_pos, sub_color
):
    """Async Generator to process Prompt to Short pipeline."""
    if not prompt:
        yield "Error: Prompt cannot be empty", None
        return

    # REL-2: Validate duration range
    min_dur, max_dur = int(min_dur), int(max_dur)
    if min_dur > max_dur:
        yield f"Error: Min duration ({min_dur}s) cannot exceed max duration ({max_dur}s).", None
        return

    job_id = uuid.uuid4().hex[:8]
    job_dir = PROMPT2SHORT_DIR / f"prompt_{job_id}"
    job_dir.mkdir(parents=True, exist_ok=True)

    chatgpt = ChatGPTService()
    elevenlabs = ElevenLabsService()
    pexels = PexelsService()
    pixabay = PixabayService()
    composer = VideoComposerService()

    try:
        yield "[1/5] Generating script with per-sentence visual anchors...", None
        enhanced, segments, specific_kw, fallback_kw, visual_descs = await chatgpt.generate_all(
            prompt, negative_prompt or "", int(min_dur), int(max_dur), model_key=ai_model_key
        )
        yield f"[1/5] Script ready: {len(segments)} sentences, {len(specific_kw)} anchor keywords.", None

        # ── Per-sentence clip search and verification ────────────────────
        yield "[2/5] Searching & verifying clips per sentence (this takes a moment)...", None

        from prompt_services.image_verifier import ImageVerifier
        verifier = ImageVerifier()

        # Maps each segment index to its chosen local clip path
        segment_clip_map: dict = {}
        clips_dir = job_dir / "clips"
        clips_dir.mkdir(exist_ok=True)
        clip_counter = 0

        # Track which clips have been reused to prefer variety
        anchor_to_clip: dict = {}  # anchor -> Path (cache same anchor reuse)

        for seg_idx, seg in enumerate(segments):
            anchor = seg.anchor_keyword.strip()
            if not anchor:
                anchor = seg.text[:60]  # fallback to sentence text

            yield f"[2/5] Sentence {seg_idx+1}/{len(segments)}: searching for '{anchor[:40]}'...", None

            # Check cache — same anchor reuses the same verified clip
            if anchor in anchor_to_clip:
                segment_clip_map[seg_idx] = anchor_to_clip[anchor]
                continue

            # Search Pexels with the anchor keyword
            try:
                candidate_urls = await pexels.search_videos([anchor], per_keyword=6)
            except Exception as e:
                candidate_urls = []
                print(f"[Pipeline] Pexels search failed for '{anchor}': {e}")

            # Fallback to pixabay if pexels returned nothing
            if not candidate_urls:
                try:
                    candidate_urls = await pixabay.search_videos([anchor], per_keyword=4)
                except Exception:
                    pass

            # Fallback to general fallback keywords for this position
            if not candidate_urls and fallback_kw:
                try:
                    fb_query = fallback_kw[seg_idx % len(fallback_kw)] if fallback_kw else prompt
                    candidate_urls = await pexels.search_videos([fb_query], per_keyword=4)
                except Exception:
                    pass

            if not candidate_urls:
                yield f"[2/5] ⚠ No clips found for '{anchor[:40]}', will reuse nearest.", None
                # Reuse the last successfully found clip
                if segment_clip_map:
                    last_path = list(segment_clip_map.values())[-1]
                    segment_clip_map[seg_idx] = last_path
                continue

            # Download candidates
            candidate_paths = []
            async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
                for url in candidate_urls[:6]:  # max 6 to verify
                    try:
                        resp = await client.get(url)
                        resp.raise_for_status()
                        out = clips_dir / f"seg{seg_idx:02d}_cand{clip_counter:03d}.mp4"
                        out.write_bytes(resp.content)
                        candidate_paths.append(out)
                        clip_counter += 1
                    except Exception:
                        continue

            if not candidate_paths:
                continue

            # Verify with web reference images + CLIP
            yield f"[2/5] Sentence {seg_idx+1}/{len(segments)}: verifying {len(candidate_paths)} clips with web images...", None
            scored = verifier.find_best_clip(
                candidate_paths,
                anchor_keyword=anchor,
                visual_description=seg.visual_description,
                top_n=1,
                min_score=0.10,  # low threshold — we always need a clip
            )

            if scored:
                best_path, best_score = scored[0]
                segment_clip_map[seg_idx] = best_path
                anchor_to_clip[anchor] = best_path
                yield f"[2/5] ✓ Sentence {seg_idx+1}: '{anchor[:35]}' → score {best_score:.3f}", None
            elif candidate_paths:
                # Just use the first one if all fail verification
                segment_clip_map[seg_idx] = candidate_paths[0]
                anchor_to_clip[anchor] = candidate_paths[0]

        # Fill any gaps with a fallback search
        for seg_idx in range(len(segments)):
            if seg_idx not in segment_clip_map:
                # Download one fallback clip
                try:
                    fb = fallback_kw[0] if fallback_kw else prompt
                    fb_urls = await pexels.search_videos([fb], per_keyword=2)
                    if fb_urls:
                        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
                            resp = await client.get(fb_urls[0])
                            out = clips_dir / f"seg{seg_idx:02d}_fallback.mp4"
                            out.write_bytes(resp.content)
                            segment_clip_map[seg_idx] = out
                except Exception:
                    # Absolute last resort: reuse any existing clip
                    if segment_clip_map:
                        segment_clip_map[seg_idx] = list(segment_clip_map.values())[0]

        yield "[3/5] Synthesizing voiceover with ElevenLabs (word-level timestamps)...", None
        full_script = " ".join(seg.text for seg in segments)
        if voice_key == "custom":
            if not custom_voice_id or not custom_voice_id.strip():
                yield "Error: Custom Voice ID cannot be empty", None
                return
            voice_id = custom_voice_id.strip()
        else:
            voice_id = ApiKeys.resolve_voice_id(voice_key)

        audio_path, word_timings = await elevenlabs.synthesize_with_timestamps(
            full_script, voice_id, job_dir
        )
        yield f"[4/5] Got {len(word_timings)} word timestamps.", None

        # ── BUG 1 FIX: Update segment timings from ElevenLabs word data ──
        # GPT's estimated start_time/end_time are WRONG after synthesis.
        # We must map the real word timings back to each segment.
        if word_timings:
            word_idx = 0
            for seg in segments:
                seg_words = seg.text.split()
                seg_word_count = len(seg_words)

                # Find the first word timing that belongs to this segment
                seg_start_idx = word_idx
                seg_end_idx = min(word_idx + seg_word_count - 1, len(word_timings) - 1)

                if seg_start_idx < len(word_timings):
                    seg.start_time = word_timings[seg_start_idx].start
                if seg_end_idx < len(word_timings):
                    seg.end_time = word_timings[seg_end_idx].end

                word_idx += seg_word_count

            # Log the corrected timings
            for i, seg in enumerate(segments):
                print(f"  Segment {i}: {seg.start_time:.2f}s – {seg.end_time:.2f}s  "
                      f"'{seg.text[:40]}...'")

        yield "[5/5] Composing final video with segment-matched clips...", None
        output_mp4 = await composer.compose(
            video_paths=None,  # Not used — we pass segment_clip_map
            audio_path=audio_path,
            segments=segments,
            subtitle_color=sub_color,
            subtitle_font="Montserrat",
            subtitle_position=sub_pos,
            output_dir=job_dir,
            word_timings=word_timings,
            segment_clip_map=segment_clip_map,
        )

        # ── Save artifacts ────────────────────────────────────────────
        # Script text file
        script_path = job_dir / "script.txt"
        script_lines = []
        for i, seg in enumerate(segments):
            script_lines.append(
                f"[{seg.start_time:.1f}s – {seg.end_time:.1f}s] "
                f"{seg.text}\n"
                f"  Anchor: {seg.anchor_keyword}\n"
            )
        script_path.write_text(
            f"Prompt: {prompt}\n"
            f"Enhanced: {enhanced}\n\n"
            f"{'='*60}\n\n"
            + "\n".join(script_lines),
            encoding="utf-8",
        )
        print(f"[Pipeline] Script saved → {script_path}")

        yield "🎉 Video Generation Complete!", str(output_mp4)

    except Exception as e:
        import traceback
        traceback.print_exc()
        yield f"⚠️ Pipeline Failed: {str(e)}", None


# ══════════════════════════════════════════════════════════════
# GRADIO UI
# ══════════════════════════════════════════════════════════════

with gr.Blocks(title="AI Video Studio v2", theme=gr.themes.Base()) as app:
    gr.Markdown("# 🎬 AI Video Studio v2")
    gr.Markdown("Two powerful AI pipelines: extract highlights from long videos, or generate shorts from a text prompt.")

    with gr.Tabs():
        # ── TAB 1: LONG TO SHORT ────────────────────────────────────
        with gr.TabItem("🎞️ Long to Short"):
            with gr.Row():
                with gr.Column(scale=1):
                    l2s_video = gr.File(label="Input Long Video", file_types=["video"])
                    l2s_topn = gr.Slider(
                        minimum=1, maximum=20, step=1, value=5,
                        label="Number of Clips to Extract"
                    )
                    with gr.Row():
                        l2s_sub_pos = gr.Dropdown(
                            choices=["Top", "Center", "Bottom"],
                            value="Center", label="Subtitle Position"
                        )
                        l2s_sub_color = gr.Dropdown(
                            choices=["Yellow", "Green", "Lime", "Red", "Blue", "Cyan"],
                            value="Yellow", label="Subtitle Color"
                        )
                    l2s_model = gr.Dropdown(
                        choices=["tiny", "base", "small", "medium"],
                        value="base", label="Whisper Model"
                    )
                    l2s_camera = gr.Radio(
                        choices=["center", "follow", "split"],
                        value="center",
                        label="Camera Mode",
                        info="center = standard crop · follow = track active speaker · split = both speakers stacked"
                    )
                    l2s_run = gr.Button("✂️ Create Shorts", variant="primary")
                    l2s_status = gr.Textbox(label="Status", interactive=False, lines=2)
                with gr.Column(scale=1):
                    l2s_output = gr.File(
                        label="Generated Shorts",
                        file_count="multiple",
                    )

            l2s_run.click(
                fn=process_long_to_short,
                inputs=[l2s_video, l2s_topn, l2s_model, l2s_camera, l2s_sub_pos, l2s_sub_color],
                outputs=[l2s_status, l2s_output]
            )

        # ── TAB 2: PROMPT TO SHORT ──────────────────────────────────
        with gr.TabItem("✍️ Prompt to Short"):
            with gr.Row():
                with gr.Column(scale=1):
                    p2s_prompt = gr.Textbox(
                        lines=3,
                        label="What is your video about?",
                        placeholder="A documentary about the Mariana Trench and its deep-sea creatures..."
                    )
                    p2s_neg = gr.Textbox(
                        lines=1,
                        label="Negative Prompt (Optional)",
                        placeholder="animated, 3d, cartoon"
                    )
                    with gr.Row():
                        p2s_min_dur = gr.Slider(
                            minimum=20, maximum=60, value=30, step=1,
                            label="Min Duration (s)"
                        )
                        p2s_max_dur = gr.Slider(
                            minimum=25, maximum=85, value=45, step=1,
                            label="Max Duration (s)"
                        )

                    voices = [(v["name"], k) for k, v in ApiKeys.PRESET_VOICES.items()]
                    voices.append(("Custom Voice ID", "custom"))
                    p2s_voice = gr.Dropdown(
                        choices=[v[1] for v in voices],
                        value="drew", label="ElevenLabs Voice Preset"
                    )
                    p2s_custom_voice = gr.Textbox(
                        label="ElevenLabs Voice ID",
                        placeholder="Enter your custom Voice ID here...",
                        visible=False
                    )

                    def toggle_custom_voice(voice_val):
                        return gr.Textbox(visible=(voice_val == "custom"))

                    p2s_voice.change(
                        fn=toggle_custom_voice,
                        inputs=[p2s_voice],
                        outputs=[p2s_custom_voice]
                    )
                    p2s_ai = gr.Dropdown(
                        choices=list(AI_MODELS.keys()),
                        value="gpt-4o-mini", label="OpenAI Script Engine"
                    )
                    with gr.Row():
                        p2s_sub_pos = gr.Dropdown(
                            choices=["Top", "Center", "Bottom"],
                            value="Center", label="Subtitle Position"
                        )
                        p2s_sub_color = gr.Dropdown(
                            choices=["Yellow", "Green", "Lime", "Red", "Blue", "Cyan"],
                            value="Yellow", label="Subtitle Color"
                        )

                    p2s_run = gr.Button("✨ Generate Video", variant="primary")
                    p2s_status = gr.Textbox(label="Status", interactive=False, lines=2)

                with gr.Column(scale=1):
                    p2s_output = gr.Video(label="Final Generated Video", format="mp4")

            p2s_run.click(
                fn=process_prompt_to_short,
                inputs=[
                    p2s_prompt, p2s_neg, p2s_min_dur, p2s_max_dur, 
                    p2s_voice, p2s_custom_voice, p2s_ai, p2s_sub_pos, p2s_sub_color
                ],
                outputs=[p2s_status, p2s_output]
            )

if __name__ == "__main__":
    # SEC-2: Bind to localhost by default (set GRADIO_HOST=0.0.0.0 for LAN access)
    host = os.getenv("GRADIO_HOST", "127.0.0.1")
    # SEC-3: Optional basic auth (set GRADIO_PASSWORD to enable)
    password = os.getenv("GRADIO_PASSWORD")
    auth = ("admin", password) if password else None
    app.queue().launch(debug = True, server_name=host, server_port=7860, auth=auth, show_error=True)
