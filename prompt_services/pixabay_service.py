"""Service for searching stock videos on Pixabay (fallback source)."""

from __future__ import annotations

from pathlib import Path

import httpx

from prompt_services.config.api_keys import ApiKeys
from .base_service import BaseService


class PixabayService(BaseService):
    """Search Pixabay for stock videos as a fallback to Pexels."""

    BASE_URL = "https://pixabay.com/api/videos/"

    def __init__(self) -> None:
        super().__init__()

    def validate_config(self) -> None:
        if not ApiKeys.PIXABAY_API_KEY:
            raise EnvironmentError("PIXABAY_API_KEY is not set")

    async def search_videos(
        self, keywords: list, per_keyword: int = 2
    ) -> list:
        """
        Search Pixabay for each keyword and return direct download URLs.

        Pixabay provides videos at several sizes; we pick 'medium'
        (typically 1280×720) to balance quality and speed.
        """
        self._logger.info("Searching Pixabay for keywords: %s", keywords)
        urls: list = []

        async with httpx.AsyncClient(timeout=30) as client:
            for kw in keywords:
                try:
                    resp = await client.get(
                        self.BASE_URL,
                        params={
                            "key": ApiKeys.PIXABAY_API_KEY,
                            "q": kw,
                            "per_page": per_keyword,
                            "video_type": "all",
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    for hit in data.get("hits", []):
                        videos = hit.get("videos", {})
                        # Prefer "medium" (720p), fall back to "small"
                        medium = videos.get("medium", {})
                        small = videos.get("small", {})
                        url = medium.get("url") or small.get("url")
                        if url:
                            urls.append(url)
                except Exception as e:
                    self._logger.warning("Pixabay search failed for '%s': %s", kw, e)

        self._logger.info("Pixabay returned %d video URLs.", len(urls))
        return urls

    async def download_videos(
        self, urls: list, output_dir: Path, start_index: int = 0
    ) -> list:
        """Download video files into *output_dir/clips/* and return local paths."""
        clips_dir = output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        self._logger.info("Downloading %d Pixabay videos …", len(urls))
        paths: list = []

        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
            for i, url in enumerate(urls):
                resp = await client.get(url)
                resp.raise_for_status()
                out = clips_dir / f"clip_{start_index + i:03d}.mp4"
                out.write_bytes(resp.content)
                paths.append(out)

        self._logger.info("Downloaded %d Pixabay videos.", len(paths))
        return paths
