"""Service for searching and downloading stock videos from Pexels."""

from __future__ import annotations

from pathlib import Path

import httpx

from prompt_services.config.api_keys import ApiKeys
from .base_service import BaseService


class PexelsService(BaseService):
    """Search Pexels for stock videos and download them locally."""

    BASE_URL = "https://api.pexels.com/videos"

    def __init__(self) -> None:
        super().__init__()
        self._headers = {"Authorization": ApiKeys.PEXELS_API_KEY}

    def validate_config(self) -> None:
        if not ApiKeys.PEXELS_API_KEY:
            raise EnvironmentError("PEXELS_API_KEY is not set")

    async def search_videos(
        self, keywords: list, per_keyword: int = 5
    ) -> list:
        """
        Search Pexels for each keyword and collect video download URLs.

        Returns a flat list of direct .mp4 URLs (SD quality to keep
        downloads fast; the final output is a short-form vertical video).
        """
        self._logger.info("Searching Pexels for keywords: %s", keywords)
        urls: list = []
        seen_ids: set = set()

        async with httpx.AsyncClient(timeout=30) as client:
            for kw in keywords:
                try:
                    resp = await client.get(
                        f"{self.BASE_URL}/search",
                        params={"query": kw, "per_page": per_keyword, "orientation": "portrait"},
                        headers=self._headers,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                    for video in data.get("videos", []):
                        vid_id = video.get("id")
                        if vid_id in seen_ids:
                            continue
                        seen_ids.add(vid_id)
                        # Pick the smallest HD-ish file
                        files = sorted(
                            video.get("video_files", []),
                            key=lambda f: f.get("width", 9999),
                        )
                        for vf in files:
                            if vf.get("width", 0) >= 720:
                                urls.append(vf["link"])
                                break
                except Exception as e:
                    self._logger.warning("Pexels search failed for '%s': %s", kw, e)

        self._logger.info("Pexels returned %d unique video URLs.", len(urls))
        return urls

    async def search_videos_tiered(
        self, specific_keywords: list, fallback_keywords: list, min_clips: int = 8
    ) -> list:
        """
        Try specific keywords first.  If we don't get enough clips,
        supplement with fallback keywords.
        """
        urls = await self.search_videos(specific_keywords, per_keyword=5)
        if len(urls) < min_clips and fallback_keywords:
            self._logger.info(
                "Only %d clips from specific keywords, trying fallback...", len(urls)
            )
            extra = await self.search_videos(fallback_keywords, per_keyword=3)
            # Deduplicate
            existing = set(urls)
            for u in extra:
                if u not in existing:
                    urls.append(u)
                    existing.add(u)
        self._logger.info("Tiered search total: %d video URLs.", len(urls))
        return urls

    async def download_videos(
        self, urls: list, output_dir: Path
    ) -> list:
        """Download video files into *output_dir* and return local paths."""
        clips_dir = output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        self._logger.info("Downloading %d videos to %s …", len(urls), clips_dir)
        paths: list = []

        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
            for i, url in enumerate(urls):
                resp = await client.get(url)
                resp.raise_for_status()
                out = clips_dir / f"clip_{i:03d}.mp4"
                out.write_bytes(resp.content)
                paths.append(out)

        self._logger.info("Downloaded %d videos.", len(paths))
        return paths
