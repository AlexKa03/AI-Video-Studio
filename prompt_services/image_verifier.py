"""
image_verifier.py
-----------------
Fetches real reference images for a subject, then uses CLIP image-to-image
similarity to verify that stock video thumbnails actually match.

Reference image sources (tried in order, best to worst reliability):
  1. Wikipedia article thumbnails — free, no rate limits, authoritative
  2. Wikimedia Commons thumbnails — free, no rate limits, high quality
  3. CLIP text-to-image           — fallback when no web images available
"""

from __future__ import annotations

import logging
import time
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Tuple

import httpx
import torch
from PIL import Image

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": "AIVideoStudio/2.0 (educational project)"
}


class ImageVerifier:
    """
    Verifies stock video thumbnails against real web reference images using CLIP.
    Image-to-image similarity is far more accurate than text-to-image for specific places.
    """

    def __init__(self):
        import open_clip
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=self._device
        )
        self._tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self._model.eval()
        logger.info("[ImageVerifier] CLIP ready on %s", self._device)

    # ──────────────────────────────────────────────────────────────
    # Reference image fetching
    # ──────────────────────────────────────────────────────────────

    def _fetch_wikipedia_thumbnail(self, query: str) -> List[Image.Image]:
        """
        Fetch main thumbnails from the Wikipedia articles most relevant to query.
        Free, no rate limits, excellent for named landmarks, cities, parks, etc.
        """
        images = []
        try:
            with httpx.Client(timeout=20, headers=_HEADERS, follow_redirects=True) as client:
                # Search Wikipedia
                r = client.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": "5",
                        "format": "json",
                    },
                )
                if r.status_code != 200 or not r.content:
                    return images
                try:
                    results = r.json().get("query", {}).get("search", [])
                except Exception:
                    return images

                for res in results[:3]:
                    pid = res.get("pageid")
                    if not pid:
                        continue

                    time.sleep(0.3)  # gentle rate limiting

                    # Get thumbnail
                    r2 = client.get(
                        "https://en.wikipedia.org/w/api.php",
                        params={
                            "action": "query",
                            "pageids": str(pid),
                            "prop": "pageimages",
                            "pithumbsize": "800",
                            "format": "json",
                        },
                    )
                    if r2.status_code != 200 or not r2.content:
                        continue
                    try:
                        pages = r2.json().get("query", {}).get("pages", {})
                    except Exception:
                        continue
                    for page_data in pages.values():
                        url = page_data.get("thumbnail", {}).get("source", "")
                        if not url:
                            continue
                        r3 = client.get(url)
                        if r3.status_code == 200:
                            img = Image.open(BytesIO(r3.content)).convert("RGB")
                            images.append(img)
                            logger.info(
                                "[ImageVerifier] Wikipedia ✓ '%s' %dx%d",
                                res.get("title", ""), img.width, img.height,
                            )

        except Exception as e:
            logger.warning("[ImageVerifier] Wikipedia fetch failed for '%s': %s", query, e)

        return images

    def _fetch_wikimedia_thumbnails(self, query: str, max_images: int = 3) -> List[Image.Image]:
        """
        Fetch thumbnail-sized images from Wikimedia Commons.
        Uses the thumbnail URL (not full-res) to avoid 403 errors.
        """
        images = []
        try:
            with httpx.Client(timeout=20, headers=_HEADERS, follow_redirects=True) as client:
                # Search Wikimedia Commons for files
                r = client.get(
                    "https://commons.wikimedia.org/w/api.php",
                    params={
                        "action": "query",
                        "generator": "search",
                        "gsrnamespace": "6",
                        "gsrsearch": f"File:{query}",
                        "gsrlimit": str(max_images * 4),
                        "prop": "imageinfo",
                        "iiprop": "url|mime|thumburl",
                        "iiurlwidth": "640",  # Request thumbnail URLs, not full-res
                        "format": "json",
                    },
                )
                pages = r.json().get("query", {}).get("pages", {})

                for page in pages.values():
                    if len(images) >= max_images:
                        break
                    info_list = page.get("imageinfo", [])
                    if not info_list:
                        continue
                    info = info_list[0]
                    mime = info.get("mime", "")
                    if not mime.startswith("image/"):
                        continue
                    # Use thumburl (smaller, no 403) instead of full url
                    url = info.get("thumburl") or info.get("url", "")
                    if not url:
                        continue
                    try:
                        r2 = client.get(url)
                        if r2.status_code == 200:
                            img = Image.open(BytesIO(r2.content)).convert("RGB")
                            images.append(img)
                            logger.info(
                                "[ImageVerifier] Wikimedia ✓ %dx%d", img.width, img.height
                            )
                    except Exception:
                        continue

        except Exception as e:
            logger.warning("[ImageVerifier] Wikimedia fetch failed for '%s': %s", query, e)

        return images

    def _fetch_reference_images(self, query: str, max_images: int = 4) -> List[Image.Image]:
        """Fetch real reference images using Wikipedia then Wikimedia Commons."""
        images = []

        images.extend(self._fetch_wikipedia_thumbnail(query))

        if len(images) < max_images:
            images.extend(
                self._fetch_wikimedia_thumbnails(query, max_images - len(images))
            )

        logger.info(
            "[ImageVerifier] Reference images for '%s': %d total", query, len(images)
        )
        return images[:max_images]

    # ──────────────────────────────────────────────────────────────
    # CLIP encoding
    # ──────────────────────────────────────────────────────────────

    def _extract_thumbnail(self, video_path: Path) -> Optional[Image.Image]:
        """Extract a representative frame from a video."""
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total // 2))
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return Image.fromarray(rgb)
        except Exception as e:
            logger.warning("[ImageVerifier] Thumbnail failed for %s: %s", video_path, e)
        return None

    @torch.no_grad()
    def _encode_image(self, img: Image.Image) -> Optional[torch.Tensor]:
        """Encode a PIL image into a normalized CLIP feature vector."""
        try:
            tensor = self._preprocess(img).unsqueeze(0).to(self._device)
            feat = self._model.encode_image(tensor)
            return feat / feat.norm(dim=-1, keepdim=True)
        except Exception:
            return None

    @torch.no_grad()
    def _encode_text(self, text: str) -> Optional[torch.Tensor]:
        """Encode text into a normalized CLIP feature vector."""
        try:
            tokens = self._tokenizer([text]).to(self._device)
            feat = self._model.encode_text(tokens)
            return feat / feat.norm(dim=-1, keepdim=True)
        except Exception:
            return None

    # ──────────────────────────────────────────────────────────────
    # Scoring
    # ──────────────────────────────────────────────────────────────

    def score_clip(
        self,
        video_path: Path,
        anchor_keyword: str,
        visual_description: str,
        reference_images: List[Image.Image],
    ) -> Tuple[float, str]:
        """
        Score a stock video against an anchor using:
        1. Image-to-image CLIP (if reference images available) — most accurate
        2. Image-to-text CLIP                                  — always available
        Returns (combined_score, method).
        """
        thumb = self._extract_thumbnail(video_path)
        if thumb is None:
            return 0.0, "failed"

        img_feat = self._encode_image(thumb)
        if img_feat is None:
            return 0.0, "failed"

        img2img_score = 0.0

        if reference_images:
            ref_scores = []
            for ref in reference_images:
                ref_feat = self._encode_image(ref)
                if ref_feat is not None:
                    ref_scores.append((img_feat @ ref_feat.T).item())
            if ref_scores:
                ref_scores.sort(reverse=True)
                img2img_score = sum(ref_scores[:2]) / min(2, len(ref_scores))

        text_feat = self._encode_text(visual_description or anchor_keyword)
        img2txt_score = (img_feat @ text_feat.T).item() if text_feat is not None else 0.0

        if reference_images and img2img_score > 0:
            combined = 0.70 * img2img_score + 0.30 * img2txt_score
            method = "img2img+txt"
        else:
            combined = img2txt_score
            method = "img2txt"

        return combined, method

    def find_best_clip(
        self,
        candidate_paths: List[Path],
        anchor_keyword: str,
        visual_description: str,
        top_n: int = 1,
        min_score: float = 0.10,
    ) -> List[Tuple[Path, float]]:
        """
        Find the best-matching clip for anchor_keyword by comparing
        video thumbnails against real web reference images.
        """
        if not candidate_paths:
            return []

        logger.info(
            "[ImageVerifier] Verifying %d clips for '%s'",
            len(candidate_paths), anchor_keyword,
        )

        reference_images = self._fetch_reference_images(anchor_keyword, max_images=4)

        scored = []
        for vp in candidate_paths:
            score, method = self.score_clip(vp, anchor_keyword, visual_description, reference_images)
            scored.append((vp, score))
            logger.info("[ImageVerifier] %s → %.4f (%s)", vp.name, score, method)

        scored.sort(key=lambda x: x[1], reverse=True)
        top = [s for s in scored if s[1] >= min_score]
        if not top:
            top = scored[:top_n]
        return top[:top_n]
