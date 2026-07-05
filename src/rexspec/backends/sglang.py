"""SGLang HTTP inference backend."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rexspec.config.schema import BackendConfig
from rexspec.eval.trace import EvalTrace

from .base import GenerationRequest, GenerationResult, InferenceBackend, SpeculativeGenerationRequest


class SGLangBackend(InferenceBackend):
    def __init__(self, config: BackendConfig) -> None:
        if config.type != "sglang":
            raise ValueError(f"SGLangBackend requires backend.type='sglang', got {config.type!r}.")
        if config.endpoint is None:
            raise ValueError("SGLangBackend requires backend.endpoint.")
        self.config = config
        self.generate_url = f"{config.endpoint.rstrip('/')}/generate"

    def health_check(self) -> None:
        return None

    def generate(self, request: GenerationRequest) -> GenerationResult:
        raw, latency_s = self._post_generate(
            text=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        result = self._parse_response(request.prompt_id, raw, latency_s)
        result.trace = EvalTrace(
            prompt_id=request.prompt_id,
            method_name="baseline",
            integration_type="baseline",
            candidate_type="none",
            target_model=request.model,
            output_tokens=result.output_tokens,
            latency_s=latency_s,
            metrics_source="sglang_response",
        )
        return result

    def generate_speculative(self, request: SpeculativeGenerationRequest) -> GenerationResult:
        raw, latency_s = self._post_generate(
            text=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )
        result = self._parse_response(request.prompt_id, raw, latency_s)
        result.trace = self._extract_trace(request, result, latency_s)
        return result

    def _post_generate(
        self,
        *,
        text: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> tuple[dict[str, Any], float]:
        payload: dict[str, Any] = {
            "text": text,
            "sampling_params": {
                "temperature": temperature,
                "top_p": top_p,
                "max_new_tokens": max_tokens,
            },
        }
        payload.update(self.config.extra_body)
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.config.extra_headers}
        request = Request(self.generate_url, data=body, headers=headers, method="POST")
        started_at = time.perf_counter()
        try:
            with urlopen(request, timeout=self.config.timeout_s) as response:
                raw_body = response.read().decode("utf-8")
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"SGLang request failed with HTTP {exc.code}: {error_body}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach SGLang endpoint {self.generate_url}: {exc}") from exc
        raw = json.loads(raw_body)
        return (raw if isinstance(raw, dict) else raw[0]), time.perf_counter() - started_at

    @staticmethod
    def _parse_response(prompt_id: str, raw: dict[str, Any], latency_s: float) -> GenerationResult:
        meta = raw.get("meta_info") or {}
        text = raw.get("text") or raw.get("generated_text") or ""
        prompt_tokens = meta.get("prompt_tokens")
        output_tokens = meta.get("completion_tokens")
        total_tokens = None
        if prompt_tokens is not None and output_tokens is not None:
            total_tokens = int(prompt_tokens) + int(output_tokens)
        return GenerationResult(
            prompt_id=prompt_id,
            text=text,
            finish_reason=meta.get("finish_reason"),
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            raw_response=raw,
            backend_metrics={"meta_info": meta},
        )

    @staticmethod
    def _extract_trace(
        request: SpeculativeGenerationRequest,
        result: GenerationResult,
        latency_s: float,
    ) -> EvalTrace:
        meta = (result.raw_response or {}).get("meta_info") or {}
        accept_length = meta.get("spec_accept_length")
        steps = meta.get("spec_verify_ct")
        accepted = None
        if accept_length is not None and steps is not None:
            accepted = int(float(accept_length) * int(steps))
        return EvalTrace(
            prompt_id=request.prompt_id,
            method_name=request.method_name,
            integration_type=request.integration_type,
            candidate_type=request.candidate_type,
            target_model=request.target_model,
            output_tokens=result.output_tokens,
            latency_s=latency_s,
            accepted_tokens=accepted,
            steps=steps,
            backend_trace_available=bool(meta),
            trace_level="backend_summary" if meta else "request",
            metrics_source="sglang_meta_info",
        )

