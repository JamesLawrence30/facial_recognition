from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from face_friend_recognizer.config import LMStudioConfig
from face_friend_recognizer.faces import encode_image_data_url, load_image_data_url


@dataclass(frozen=True)
class RecognitionResult:
    match: str
    confidence: int
    reason: str
    raw_response: str


class LMStudioClient:
    def __init__(self, config: LMStudioConfig) -> None:
        self.config = config

    def _request_json(self, path: str, payload: dict | None = None) -> dict:
        url = f"{self.config.base_url}{path}"
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            method="POST" if payload is not None else "GET",
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                "Could not reach LM Studio. Start the local server and confirm the "
                f"OpenAI-compatible API is available at {self.config.base_url}."
            ) from exc

    def list_models(self) -> list[str]:
        data = self._request_json("/models")
        return [item["id"] for item in data.get("data", []) if "id" in item]

    def resolve_model(self) -> str:
        model_hint = self.config.model_hint
        model_ids = self.list_models()
        if not model_ids:
            return model_hint

        for model_id in model_ids:
            if model_id == model_hint:
                return model_id

        lowered_hint = model_hint.lower()
        for model_id in model_ids:
            if lowered_hint in model_id.lower():
                return model_id

        return model_hint

    def identify_person(
        self,
        target_face: Image.Image,
        reference_images: dict[str, list[Path]],
        model_name: str,
    ) -> RecognitionResult:
        allowed_names = list(reference_images)
        content: list[dict] = [
            {
                "type": "text",
                "text": (
                    f"Labels: {', '.join(allowed_names)}, unknown. "
                    "Match the target face to the labeled references using facial features only. "
                    "Return unknown if unclear or not a good match. "
                    "Confidence: 0-35 unknown/weak, 40-65 uncertain, 66-84 likely, 85-100 strong. "
                    "Keep reason very short."
                ),
            }
        ]

        for person_name, paths in reference_images.items():
            content.append({"type": "text", "text": f"Label {person_name}."})
            for path in paths:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": load_image_data_url(path)},
                    }
                )

        content.append({"type": "text", "text": "Target webcam face."})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_data_url(target_face)},
            }
        )

        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Face-match classifier. Return schema only."
                    ),
                },
                {"role": "user", "content": content},
            ],
            "response_format": self._build_response_format(allowed_names),
            "temperature": 0.1,
            "max_tokens": 48,
            "stream": False,
        }
        data = self._request_json("/chat/completions", payload)

        raw_response = self._extract_message_text(data)
        parsed = self._parse_response(raw_response, allowed_names)
        return RecognitionResult(
            match=parsed["match"],
            confidence=parsed["confidence"],
            reason=parsed["reason"],
            raw_response=raw_response,
        )

    @staticmethod
    def _build_response_format(allowed_names: list[str]) -> dict:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "face_match_response",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "match": {
                            "type": "string",
                            "enum": [*allowed_names, "unknown"],
                        },
                        "confidence": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 100,
                        },
                        "reason": {
                            "type": "string",
                            "maxLength": 80,
                        },
                    },
                    "required": ["match", "confidence", "reason"],
                    "additionalProperties": False,
                },
            },
        }

    @staticmethod
    def _extract_message_text(data: dict) -> str:
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("LM Studio returned no choices.")

        message = choices[0].get("message", {})
        content = message.get("content", "")
        reasoning_content = message.get("reasoning_content", "")

        if isinstance(content, str):
            text = content.strip()
            if text:
                return text
            if isinstance(reasoning_content, str):
                return reasoning_content.strip()
            return text

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(item.get("text", ""))
            text = "\n".join(part for part in parts if part).strip()
            if text:
                return text
            if isinstance(reasoning_content, str):
                return reasoning_content.strip()
            return text

        if isinstance(reasoning_content, str) and reasoning_content.strip():
            return reasoning_content.strip()

        return str(content).strip()

    @staticmethod
    def _parse_response(raw_response: str, allowed_names: list[str]) -> dict[str, str | int]:
        try:
            return LMStudioClient._parse_json_response(raw_response, allowed_names)
        except Exception:  # noqa: BLE001
            return LMStudioClient._fallback_parse_response(raw_response, allowed_names)

    @staticmethod
    def _parse_json_response(raw_response: str, allowed_names: list[str]) -> dict[str, str | int]:
        match = re.search(r"\{.*\}", raw_response, flags=re.DOTALL)
        if not match:
            raise RuntimeError(f"Model did not return JSON: {raw_response}")

        data = json.loads(match.group(0))
        candidate = str(data.get("match", "unknown")).strip()
        confidence = int(float(data.get("confidence", 0)))
        reason = str(data.get("reason", "")).strip() or "No reason returned."

        allowed_lookup = {name.lower(): name for name in allowed_names}
        normalized = allowed_lookup.get(candidate.lower(), "unknown")
        normalized_confidence = LMStudioClient._normalize_confidence(normalized, confidence)

        return {
            "match": normalized,
            "confidence": normalized_confidence,
            "reason": reason,
        }

    @staticmethod
    def _fallback_parse_response(raw_response: str, allowed_names: list[str]) -> dict[str, str | int]:
        allowed_lookup = {name.lower(): name for name in allowed_names}
        lowered_response = raw_response.lower()
        matched_names = [
            canonical
            for lowered_name, canonical in allowed_lookup.items()
            if re.search(rf"\b{re.escape(lowered_name)}\b", lowered_response)
        ]

        if "unknown" in lowered_response:
            match_name = "unknown"
        elif len(matched_names) == 1:
            match_name = matched_names[0]
        else:
            match_name = "unknown"

        confidence_match = re.search(r"(\d{1,3})\s*%", raw_response)
        if confidence_match:
            confidence = int(confidence_match.group(1))
        else:
            confidence = 0 if match_name == "unknown" else 50

        cleaned_reason = " ".join(raw_response.split())
        reason = cleaned_reason[:200] if cleaned_reason else "Model returned an unstructured answer."

        return {
            "match": match_name,
            "confidence": LMStudioClient._normalize_confidence(match_name, confidence),
            "reason": reason,
        }

    @staticmethod
    def _normalize_confidence(match_name: str, confidence: int) -> int:
        bounded = max(0, min(confidence, 100))
        if match_name != "unknown" and bounded == 0:
            # A named match with 0% is misleading; use a conservative fallback.
            return 60
        return bounded
