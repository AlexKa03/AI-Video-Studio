"""Service for all LLM interactions (OpenAI GPT + local Ollama models)."""

from __future__ import annotations

import json
from openai import AsyncOpenAI

from prompt_services.config.api_keys import ApiKeys
from prompt_services.models.generation_request import ScriptSegment
from .base_service import BaseService

# ── Available AI models ──────────────────────────────────────────
AI_MODELS: dict = {
    "gpt-4o-mini": {
        "label": "GPT-4o Mini",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "description": "Fast & affordable (OpenAI)",
    },
    "gpt-4o": {
        "label": "GPT-4o",
        "provider": "openai",
        "model": "gpt-4o",
        "description": "Most capable (OpenAI)",
    },
}

DEFAULT_MODEL = "gpt-4o-mini"


class ChatGPTService(BaseService):
    """Handles prompt enhancement, script generation, and keyword extraction."""

    def __init__(self) -> None:
        super().__init__()
        self._clients: dict[str, AsyncOpenAI] = {}

        if ApiKeys.OPENAI_API_KEY:
            self._clients["openai"] = AsyncOpenAI(api_key=ApiKeys.OPENAI_API_KEY)

    def validate_config(self) -> None:
        if not ApiKeys.OPENAI_API_KEY:
            raise EnvironmentError("OPENAI_API_KEY is not set")

    def _get_client_and_model(self, model_key: str) -> tuple:
        cfg = AI_MODELS.get(model_key, AI_MODELS[DEFAULT_MODEL])
        provider = cfg["provider"]
        model_name = cfg["model"]

        client = self._clients.get(provider)
        if not client:
            self._logger.warning("Provider '%s' not configured, falling back to OpenAI", provider)
            client = self._clients.get("openai")
            model_name = AI_MODELS[DEFAULT_MODEL]["model"]

        if not client:
            raise EnvironmentError("No AI provider is configured. Set OPENAI_API_KEY.")

        return client, model_name

    async def generate_all(
        self,
        raw_prompt: str,
        negative_prompt: str,
        min_duration: int,
        max_duration: int,
        model_key: str = DEFAULT_MODEL,
    ) -> tuple:
        """
        Generate script with per-sentence anchor keywords for precise video matching.

        Each sentence gets:
        - anchor_keyword: ONE specific, searchable subject (place/landmark/object)
        - visual_description: what the viewer should literally see

        Returns (enhanced_prompt, segments, specific_kw, fallback_kw, visual_descs)
        """
        client, model_name = self._get_client_and_model(model_key)

        # 150 words per minute = 2.5 words per second
        min_words = int(min_duration * 2.5)
        max_words = int(max_duration * 2.5)

        system_msg = (
            "You are an expert short-form documentary video producer. "
            "Given a raw user prompt, perform ALL of the following in one response:\n\n"
            "1. **Enhanced prompt** — fix spelling/grammar and enrich for clarity.\n\n"
            "2. **Voice-over script** — write a compelling, naturally-paced voice-over.\n"
            f"   ⚠ CRITICAL LENGTH RULE: The voiceover MUST contain EXACTLY between {min_words} and {max_words} words "
            f"in total to hit the target duration of {min_duration}-{max_duration} seconds. Count your words!\n"
            "   IMPORTANT: Each script entry is ONE sentence or short thought.\n\n"
            "   For EACH sentence provide:\n"
            "   - text: the spoken sentence\n"
            "   - start_time / end_time: float seconds\n"
            "   - anchor_keyword: THE SINGLE most important visual subject for stock footage search.\n"
            "     \n"
            "     ⚠ CRITICAL CONTEXT RULE: The anchor_keyword must ALWAYS be relevant to\n"
            "     the OVERALL video topic AND the specific sentence. The video will search\n"
            "     for stock footage using this keyword — it must show something a viewer of\n"
            "     THIS documentary would expect to see.\n"
            "     \n"
            "     ✗ BAD: In a forex trading video, sentence 'our daily bread' → 'bread bakery'\n"
            "     ✓ GOOD: In a forex trading video, sentence 'our daily bread' → 'forex trading profit charts'\n"
            "     ✗ BAD: In a Sofia guide, sentence 'the city has a dog-friendly culture' → 'dog park'\n"
            "     ✓ GOOD: In a Sofia guide, sentence 'the city has a dog-friendly culture' → 'Sofia Bulgaria city park people walking dogs'\n"
            "     \n"
            "     Rules for HYPER-SPECIFIC keywords:\n"
            "     • Named places: 'Alexander Nevsky Cathedral Sofia Bulgaria'\n"
            "     • Named parks: 'Borisova Gradina park Sofia Bulgaria'\n"
            "     • Named festivals: 'Bulgarian Rose Valley festival'\n"
            "     • Objects in context: 'banitsa pastry Bulgarian breakfast'\n"
            "     ⚠ NEVER use vague terms like 'city', 'beautiful', 'people', 'view'.\n"
            "     ⚠ ALWAYS include country/city context for locations.\n"
            "     ⚠ NEVER anchor on metaphors, figures of speech, or unrelated words.\n"
            "   - visual_description: one sentence describing the exact visual the viewer should see.\n"
            "     Example: 'The golden domed Alexander Nevsky Cathedral exterior in Sofia, Bulgaria'\n\n"
            "3. **Fallback keywords** (5-8): broader backup search terms if the anchor fails.\n"
            "   Example fallbacks for a Sofia video: ['Bulgaria capital city', 'Sofia skyline', "
            "'Eastern European architecture', 'Bulgarian landmarks']\n\n"
            "Return ONLY valid JSON (no markdown fences):\n"
            "{\n"
            '  "enhanced_prompt": "...",\n'
            '  "script": [\n'
            "    {\n"
            '      "text": "Sofia is Bulgaria\'s vibrant capital.",\n'
            '      "start_time": 0.0,\n'
            '      "end_time": 3.5,\n'
            '      "anchor_keyword": "Sofia Bulgaria capital city aerial view",\n'
            '      "visual_description": "Aerial panoramic view of Sofia city center Bulgaria"\n'
            "    },\n"
            "    {\n"
            '      "text": "The Alexander Nevsky Cathedral stands as its crown jewel.",\n'
            '      "start_time": 3.5,\n'
            '      "end_time": 7.0,\n'
            '      "anchor_keyword": "Alexander Nevsky Cathedral Sofia Bulgaria",\n'
            '      "visual_description": "Exterior of Alexander Nevsky Cathedral golden domes Sofia"\n'
            "    }\n"
            "  ],\n"
            '  "fallback_keywords": ["Bulgaria capital", "Sofia cityscape", ...]\n'
            "}"
        )

        user_msg = f"Topic: {raw_prompt}"
        if negative_prompt:
            user_msg += f"\n\nDo NOT include or reference: {negative_prompt}"

        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.7,
            max_tokens=3000,
        )

        raw = response.choices[0].message.content.strip()

        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
        if raw.endswith("```"):
            raw = raw.rsplit("```", 1)[0]
        raw = raw.strip()

        data: dict = json.loads(raw)

        enhanced = data["enhanced_prompt"]
        segments = [
            ScriptSegment(
                text=seg["text"],
                start_time=seg["start_time"],
                end_time=seg["end_time"],
                anchor_keyword=seg.get("anchor_keyword", ""),
                visual_description=seg.get("visual_description", ""),
            )
            for seg in data["script"]
        ]

        fallback_keywords: list = data.get("fallback_keywords", [])
        # Also extract anchor keywords as the "specific" keyword list
        specific_keywords = [seg.anchor_keyword for seg in segments if seg.anchor_keyword]
        visual_descs = [seg.visual_description for seg in segments]

        self._logger.info(
            "AI generation: %d segments, anchors: %s",
            len(segments),
            [seg.anchor_keyword[:30] for seg in segments],
        )
        return enhanced, segments, specific_keywords, fallback_keywords, visual_descs
