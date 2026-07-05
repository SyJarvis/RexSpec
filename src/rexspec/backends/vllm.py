"""vLLM OpenAI-compatible inference backend."""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rexspec.config.schema import BackendConfig
from rexspec.eval.trace import EvalTrace

from .base import GenerationRequest, GenerationResult, InferenceBackend, SpeculativeGenerationRequest


class VLLMBackend(InferenceBackend):
    def __init__(self, config: BackendConfig) -> None:
        if config.type != "vllm":
            raise ValueError(f"VLLMBackend requires backend.type='vllm', got {config.type!r}.")
        if config.endpoint is None:
            raise ValueError("VLLMBackend requires backend.endpoint.")
        self.config = config
        self.chat_completions_url = self._join_endpoint(config.endpoint, "chat/completions")
        self.models_url = self._join_endpoint(config.endpoint, "models")
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        launch = self.config.launch
        if not launch.get("enabled", False):
            return
        command = launch.get("command")
        if not command:
            raise ValueError("backend.launch.command is required when backend.launch.enabled is true.")
        if isinstance(command, str):
            self._process = subprocess.Popen(command, shell=True)
        else:
            self._process = subprocess.Popen(list(command))

    def health_check(self) -> None:
        deadline = time.perf_counter() + float(self.config.launch.get("wait_timeout_s", 0) or 0)
        while True:
            try:
                with urlopen(self.models_url, timeout=min(self.config.timeout_s, 10.0)) as response:
                    response.read()
                return
            except URLError as exc:
                if self._process is not None and time.perf_counter() < deadline:
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Could not reach vLLM models endpoint {self.models_url}: {exc}") from exc

    def close(self) -> None:
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._process = None

    @staticmethod
    def _join_endpoint(endpoint: str, path: str) -> str:
        endpoint = endpoint.rstrip("/")
        if endpoint.endswith("/v1"):
            return f"{endpoint}/{path}"
        return f"{endpoint}/v1/{path}"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        payload = self._base_payload(
            model=request.model,
            prompt=request.prompt,
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop=request.stop,
        )
        payload.update(self.config.extra_body)
        raw, latency_s = self._post_json(payload)
        result = self._parse_response(request.prompt_id, raw, latency_s)
        result.trace = EvalTrace(
            prompt_id=request.prompt_id,
            method_name="baseline",
            integration_type="baseline",
            candidate_type="none",
            target_model=request.model,
            output_tokens=result.output_tokens,
            latency_s=latency_s,
        )
        return result

    def generate_speculative(self, request: SpeculativeGenerationRequest) -> GenerationResult:
        payload = self._base_payload(
            model=request.target_model,
            prompt=request.prompt,
            messages=request.messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            stop=request.stop,
        )
        payload.update(self.config.extra_body)
        payload.update(request.backend_config.get("extra_body", {}))
        if "payload" in request.backend_config:
            payload.update(request.backend_config["payload"])

        speculative_config = request.backend_config.get("speculative_config")
        if speculative_config is None and request.method_config:
            speculative_config = request.method_config.get("speculative_config")
        if speculative_config is not None:
            payload["speculative_config"] = speculative_config

        raw, latency_s = self._post_json(payload)
        result = self._parse_response(request.prompt_id, raw, latency_s)
        result.trace = self._extract_trace(request, result, latency_s)
        return result

    @staticmethod
    def _base_payload(
        *,
        model: str,
        prompt: str,
        messages: list[dict[str, str]] | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: list[str] | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if stop:
            payload["stop"] = stop
        payload["messages"] = messages or [{"role": "user", "content": prompt}]
        return payload

    def _post_json(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }
        request = Request(self.chat_completions_url, data=body, headers=headers, method="POST")
        started_at = time.perf_counter()
        try:
            with urlopen(request, timeout=self.config.timeout_s) as response:
                raw_body = response.read().decode("utf-8")
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"vLLM request failed with HTTP {exc.code}: {error_body}") from exc
        except URLError as exc:
            raise RuntimeError(f"Could not reach vLLM endpoint {self.chat_completions_url}: {exc}") from exc
        latency_s = time.perf_counter() - started_at
        return json.loads(raw_body), latency_s

    @staticmethod
    def _parse_response(prompt_id: str, raw: dict[str, Any], latency_s: float) -> GenerationResult:
        choices = raw.get("choices") or []
        first_choice = choices[0] if choices else {}
        message = first_choice.get("message") or {}
        text = message.get("content") or first_choice.get("text") or ""
        usage = raw.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
        total_tokens = usage.get("total_tokens")
        return GenerationResult(
            prompt_id=prompt_id,
            text=text,
            finish_reason=first_choice.get("finish_reason"),
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            output_tokens=completion_tokens,
            total_tokens=total_tokens,
            raw_response=raw,
        )

    @staticmethod
    def _extract_trace(
        request: SpeculativeGenerationRequest,
        result: GenerationResult,
        latency_s: float,
    ) -> EvalTrace:
        raw = result.raw_response or {}
        stats = raw.get("speculative_stats") or raw.get("spec_decode_stats") or {}
        accepted = stats.get("accepted_tokens")
        proposed = stats.get("proposed_tokens")
        rejected = stats.get("rejected_tokens")
        if rejected is None and accepted is not None and proposed is not None:
            rejected = proposed - accepted
        return EvalTrace(
            prompt_id=request.prompt_id,
            method_name=request.method_name,
            integration_type=request.integration_type,
            candidate_type=request.candidate_type,
            target_model=request.target_model,
            output_tokens=result.output_tokens,
            latency_s=latency_s,
            proposed_tokens=proposed,
            accepted_tokens=accepted,
            rejected_tokens=rejected,
            steps=stats.get("steps"),
            per_step=stats.get("per_step") or [],
            backend_trace_available=bool(stats),
            trace_level="backend_summary" if stats else "request",
            metrics_source="vllm_speculative_stats" if stats else "openai_compatible_response",
        )
