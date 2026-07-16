"""Local Transformers inference backend for Qwen3 + DFlash."""

from __future__ import annotations

import importlib
import time
from typing import Any

from rexspec.config.schema import BackendConfig
from rexspec.eval.trace import EvalTrace
from rexspec.speculative import SpecRunnerContext, SpeculativeRunner, create_runner

from .base import GenerationRequest, GenerationResult, InferenceBackend, SpeculativeGenerationRequest


class TransformersBackend(InferenceBackend):
    def __init__(self, config: BackendConfig) -> None:
        if config.type != "transformers":
            raise ValueError(f"TransformersBackend requires backend.type='transformers', got {config.type!r}.")
        self.config = config
        self.tokenizer = None
        self.target = None
        self.torch = None
        self._model_kwargs: dict[str, Any] = {}
        self._device = None
        self._runners: dict[str, SpeculativeRunner] = {}

    def start(self) -> None:
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        torch = importlib.import_module("torch")
        self.torch = torch
        device = self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device
        dtype = _torch_dtype(torch, self.config.dtype)
        model_kwargs = {
            "dtype": dtype,
            "trust_remote_code": True,
            **self.config.model_kwargs,
        }
        if self.config.attn_implementation is not None:
            model_kwargs["attn_implementation"] = self.config.attn_implementation
        self._model_kwargs = model_kwargs

        tokenizer_path = self.config.tokenizer or self.config.target_model
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            **self.config.tokenizer_kwargs,
        )
        target_cfg = AutoConfig.from_pretrained(self.config.target_model, trust_remote_code=True)
        target_arch = (target_cfg.architectures or [""])[0]
        target_cls = (
            AutoModelForImageTextToText
            if target_arch.endswith("ConditionalGeneration")
            else AutoModelForCausalLM
        )
        self.target = target_cls.from_pretrained(self.config.target_model, **model_kwargs).to(device).eval()

    def health_check(self) -> None:
        if self.tokenizer is None or self.target is None:
            raise RuntimeError("TransformersBackend has not loaded tokenizer and target model.")

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.health_check()
        input_ids = self._encode(prompt=request.prompt, messages=request.messages)
        stop_token_ids = self._stop_token_ids()
        generation_kwargs = {
            "input_ids": input_ids,
            "max_new_tokens": request.max_tokens,
            "eos_token_id": stop_token_ids,
            "pad_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if request.temperature > 0:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = request.temperature
        else:
            generation_kwargs["do_sample"] = False

        started_at = _cuda_time(self.torch, self.target.device)
        with self.torch.inference_mode():
            output_ids = self.target.generate(**generation_kwargs)
        latency_s = _cuda_time(self.torch, self.target.device) - started_at

        generated_ids = output_ids[0, input_ids.shape[1] :].tolist()
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        result = GenerationResult(
            prompt_id=request.prompt_id,
            text=text,
            finish_reason=None,
            latency_s=latency_s,
            prompt_tokens=input_ids.shape[1],
            output_tokens=len(generated_ids),
            total_tokens=output_ids.shape[1],
            output_token_ids=generated_ids,
            backend_metrics={
                "generated_tokens": len(generated_ids),
                "elapsed_seconds": latency_s,
                "tokens_per_second": len(generated_ids) / latency_s if latency_s > 0 else 0.0,
            },
        )
        result.trace = EvalTrace(
            prompt_id=request.prompt_id,
            method_name="baseline",
            integration_type="baseline",
            candidate_type="none",
            target_model=request.model,
            output_tokens=result.output_tokens,
            latency_s=latency_s,
            metrics_source="transformers_generate",
        )
        return result

    def generate_speculative(self, request: SpeculativeGenerationRequest) -> GenerationResult:
        self.health_check()
        runner = self._resolve_runner(request)
        input_ids = self._encode(prompt=request.prompt, messages=request.messages)
        started_at = _cuda_time(self.torch, self.target.device)
        generation = runner.generate(request, input_ids, self._stop_token_ids())
        latency_s = _cuda_time(self.torch, self.target.device) - started_at
        output_ids = generation.output_ids[0].tolist()
        generated_ids = generation.output_ids[0, generation.num_input_tokens :].tolist()
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        artifacts = {}
        if getattr(self, "context", None) is not None and self.context.collect_artifacts:
            artifacts = self._write_artifact(request.prompt_id, generation)

        result = GenerationResult(
            prompt_id=request.prompt_id,
            text=text,
            finish_reason=None,
            latency_s=latency_s,
            prompt_tokens=generation.num_input_tokens,
            output_tokens=generation.num_output_tokens,
            total_tokens=len(output_ids),
            output_token_ids=generated_ids,
            backend_metrics={
                "generated_tokens": generation.num_output_tokens,
                "elapsed_seconds": latency_s,
                "tokens_per_second": generation.num_output_tokens / latency_s if latency_s > 0 else 0.0,
                "time_to_first_token": generation.time_to_first_token,
                "time_per_output_token": generation.time_per_output_token,
                "acceptance_lengths": generation.stats.acceptance_lengths,
                "advance_lengths": generation.stats.advance_lengths,
                "accepted_draft_tokens": generation.stats.accepted_draft_tokens,
                "proposed_draft_tokens": generation.stats.proposed_draft_tokens,
                "acceptance_rate": generation.stats.acceptance_rate,
                "avg_acceptance_length": generation.stats.avg_acceptance_length,
                "avg_advance_length": generation.stats.avg_advance_length,
                "target_forward_count": getattr(
                    generation.stats, "target_forward_count", None
                ),
            },
            artifacts=artifacts,
        )
        result.trace = self._trace_from_generation(
            prompt_id=request.prompt_id,
            method_name=request.method_name,
            integration_type=request.integration_type,
            candidate_type=request.candidate_type,
            output_tokens=generation.num_output_tokens,
            latency_s=latency_s,
            target_model=self.config.target_model,
            generation=generation,
        )
        return result

    def _resolve_runner(self, request: SpeculativeGenerationRequest) -> SpeculativeRunner:
        method_name = request.method_name
        runner = self._runners.get(method_name)
        if runner is None:
            runner = create_runner(method_name, import_path=request.method_config.get("runner"))
            runner.start(
                SpecRunnerContext(
                    target=self.target,
                    tokenizer=self.tokenizer,
                    torch=self.torch,
                    device=self._device,
                    draft_model_path=self.config.draft_model,
                    model_kwargs=self._model_kwargs,
                    backend_config=self.config,
                )
            )
            self._runners[method_name] = runner
        return runner

    def close(self) -> None:
        for runner in self._runners.values():
            runner.close()
        self._runners.clear()

    def _encode(self, *, prompt: str, messages: list[dict[str, str]] | None):
        if messages and hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self.config.tokenizer_kwargs.get("chat_template_kwargs", {}),
            )
        else:
            text = prompt
        return self.tokenizer.encode(text, return_tensors="pt").to(self.target.device)

    def _stop_token_ids(self) -> list[int] | None:
        token_ids = []
        for token_id in [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")]:
            if isinstance(token_id, int) and token_id >= 0:
                token_ids.append(token_id)
        if not token_ids:
            return None
        return sorted(set(token_ids))

    def _write_artifact(self, prompt_id: str, generation: Any) -> dict[str, str]:
        artifact_dir = self.context.artifact_dir
        artifact_dir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in prompt_id)
        path = artifact_dir / f"{safe_id}.pt"
        self.torch.save(
            {
                "output_ids": generation.output_ids.cpu(),
                "num_input_tokens": generation.num_input_tokens,
                "num_output_tokens": generation.num_output_tokens,
                "acceptance_lengths": generation.stats.acceptance_lengths,
                "advance_lengths": generation.stats.advance_lengths,
            },
            path,
        )
        return {"torch": str(path)}

    @staticmethod
    def _trace_from_generation(
        *,
        prompt_id: str,
        method_name: str,
        integration_type: str,
        candidate_type: str,
        output_tokens: int,
        latency_s: float,
        target_model: str,
        generation: Any,
    ) -> EvalTrace:
        stats = generation.stats
        per_step = [
            {
                "step": idx,
                "accepted_draft_tokens": accepted,
                "advance_tokens": stats.advance_lengths[idx],
            }
            for idx, accepted in enumerate(stats.acceptance_lengths)
        ]
        return EvalTrace(
            prompt_id=prompt_id,
            method_name=method_name,
            integration_type=integration_type,
            candidate_type=candidate_type,
            target_model=target_model,
            output_tokens=output_tokens,
            latency_s=latency_s,
            proposed_tokens=stats.proposed_draft_tokens,
            accepted_tokens=stats.accepted_draft_tokens,
            rejected_tokens=stats.proposed_draft_tokens - stats.accepted_draft_tokens,
            steps=stats.num_steps,
            per_step=per_step,
            backend_trace_available=bool(stats.num_steps),
            trace_level="token_acceptance",
            metrics_source="transformers_dflash",
        )


def _torch_dtype(torch, name: str):
    if name in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if name in {"float16", "fp16"}:
        return torch.float16
    if name in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {name}")


def _cuda_time(torch, device=None) -> float:
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()
