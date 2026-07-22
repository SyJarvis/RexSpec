"""HTTP benchmark entry point."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rexspec.config.schema import (
    BackendConfig,
    BenchmarkConfig,
    EvalConfig,
    GenerationConfig,
    MethodConfig,
    MetricsConfig,
    ProjectConfig,
)
from rexspec.data import BenchmarkSample, load_benchmark
from rexspec.model_hub import resolve_model_path


@dataclass(slots=True)
class BenchmarkRequestResult:
    prompt_id: str
    prompt: str
    latency_s: float
    text: str
    output_token_ids: list[int] | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    meta_info: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RexSpec benchmark.")
    parser.add_argument("--backend", choices=["transformers", "sglang", "vllm"], required=True)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--spec-algo", choices=["dflash", "dflash_base"], default=None)
    parser.add_argument("--spec-model", default=None)
    parser.add_argument("--model-hub", choices=["huggingface", "hf", "modelscope", "ms"], default=None)
    parser.add_argument("--num-prompts", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=3600.0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attention-backend", default="sdpa")
    parser.add_argument("--draft-tokens", type=int, default=16)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    payload = run_benchmark(args)
    _print_summary(payload["metrics"])
    print(f"\nWrote RexSpec benchmark outputs to: {payload['output_dir']}")


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.backend == "transformers":
        return run_transformers_benchmark(args)
    return run_http_benchmark(args)


def run_http_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.base_url is None:
        raise ValueError(f"--base-url is required for --backend {args.backend}.")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1.")
    if args.num_prompts < 1:
        raise ValueError("--num-prompts must be >= 1.")

    samples = load_benchmark(
        BenchmarkConfig(
            name=args.dataset,
            max_samples=args.num_prompts + args.concurrency,
            cache_dir=args.cache_dir,
        ),
        seed=args.seed,
    )
    prompts = _prepare_http_inputs(samples, args)
    warmup_count = min(args.concurrency, len(prompts))
    warmup_prompts = prompts[:warmup_count]
    benchmark_prompts = prompts[warmup_count : warmup_count + args.num_prompts]
    if not benchmark_prompts:
        raise ValueError("No benchmark prompts available after warmup.")

    from tqdm.auto import tqdm

    for sample, request_input in tqdm(warmup_prompts, desc="warmup", unit="req"):
        _send_http(args, request_input, max_new_tokens=min(args.max_new_tokens, 16))

    vllm_metrics_before = (
        _fetch_vllm_spec_metrics(args.base_url, args.timeout_s)
        if args.backend == "vllm"
        else None
    )
    started_at = time.perf_counter()
    results = _run_concurrent_http(args, benchmark_prompts)
    wall_time_s = time.perf_counter() - started_at
    metrics = _aggregate_http_results(
        results,
        wall_time_s=wall_time_s,
        backend=args.backend,
        dataset=args.dataset,
        num_prompts=len(results),
        concurrency=args.concurrency,
    )
    if vllm_metrics_before is not None:
        vllm_metrics_after = _fetch_vllm_spec_metrics(args.base_url, args.timeout_s)
        _add_vllm_spec_metrics(metrics, vllm_metrics_before, vllm_metrics_after)

    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "config.json", vars(args))
    _write_json(output_dir / "metrics.json", metrics)
    _write_results_jsonl(output_dir / "results.jsonl", results)
    return {"metrics": metrics, "output_dir": str(output_dir), "results": results}


def run_transformers_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if args.concurrency != 1:
        raise ValueError("--backend transformers currently supports only --concurrency 1.")
    config = _build_transformers_eval_config(args)
    from rexspec.backends import create_backend
    from rexspec.eval import SpeculativeEvaluator

    evaluator = SpeculativeEvaluator(config, create_backend(config.backend))
    mode = "speculative" if args.spec_algo else "baseline"
    payload = evaluator.run(mode)
    metrics = payload.get("speculative") or payload.get("baseline") or {}
    return {
        "metrics": {
            "backend": args.backend,
            "dataset": args.dataset,
            "num_prompts": metrics.get("num_prompts", args.num_prompts),
            "concurrency": 1,
            **metrics,
        },
        "output_dir": config.project.output_dir,
        "results": [],
    }


def _build_transformers_eval_config(args: argparse.Namespace) -> EvalConfig:
    target_model = resolve_model_path(args.model, model_hub=args.model_hub)
    draft_model = resolve_model_path(args.spec_model, model_hub=args.model_hub)
    if args.spec_algo in {"dflash", "dflash_base"} and draft_model is None:
        raise ValueError(
            f"--spec-model is required when --spec-algo {args.spec_algo} is used."
        )

    output_dir = args.output_dir or str(_default_output_dir(args))
    method = MethodConfig()
    if args.spec_algo in {"dflash", "dflash_base"}:
        method = MethodConfig(
            name=args.spec_algo,
            family="external_drafter",
            candidate_type="block",
            draft_checkpoint=draft_model,
            requires_target_hidden_states=True,
            config={"block_size": args.draft_tokens},
        )

    return EvalConfig(
        project=ProjectConfig(
            name=Path(output_dir).name,
            output_dir=output_dir,
            seed=args.seed,
        ),
        backend=BackendConfig(
            type="transformers",
            target_model=target_model,
            draft_model=draft_model,
            device=args.device,
            dtype=args.dtype,
            attn_implementation=args.attention_backend,
            tokenizer_kwargs={"chat_template_kwargs": {"enable_thinking": args.enable_thinking}},
            data={"show_progress": True},
        ),
        benchmark=BenchmarkConfig(
            name=args.dataset,
            max_samples=args.num_prompts,
            cache_dir=args.cache_dir,
        ),
        generation=GenerationConfig(
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        ),
        method=method,
        metrics=MetricsConfig(collect_trace=True),
    )


def _prepare_http_inputs(
    samples: list[BenchmarkSample],
    args: argparse.Namespace,
) -> list[tuple[BenchmarkSample, Any]]:
    if args.backend == "vllm":
        return [(sample, sample.messages) for sample in samples]

    tokenizer = _load_tokenizer(args.model)
    prepared = []
    for sample in samples:
        if tokenizer is None:
            prepared.append((sample, sample.prompt))
        else:
            prepared.append((sample, _apply_chat_template(tokenizer, sample.messages, args.enable_thinking)))
    return prepared


def _load_tokenizer(model: str):
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError:
        return None
    return AutoTokenizer.from_pretrained(model, trust_remote_code=True)


def _apply_chat_template(tokenizer, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    if not hasattr(tokenizer, "apply_chat_template"):
        return "\n".join(message.get("content", "") for message in messages)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _run_concurrent_http(
    args: argparse.Namespace,
    prompts: list[tuple[BenchmarkSample, Any]],
) -> list[BenchmarkRequestResult]:
    from tqdm.auto import tqdm

    results: list[BenchmarkRequestResult] = []
    accept_lengths: list[float] = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                _run_one_http,
                args,
                sample,
                request_input,
            ): sample.prompt_id
            for sample, request_input in prompts
        }
        with tqdm(total=len(futures), desc="benchmark", unit="req") as pbar:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                meta = result.meta_info or {}
                last_acc = meta.get("spec_accept_length")
                if last_acc is not None:
                    accept_lengths.append(float(last_acc))
                    pbar.set_postfix(
                        last_acc=f"{float(last_acc):.2f}",
                        mean_acc=f"{statistics.fmean(accept_lengths):.2f}",
                        refresh=False,
                    )
                pbar.update(1)
    results.sort(key=lambda result: result.prompt_id)
    return results


def _run_one_http(
    args: argparse.Namespace,
    sample: BenchmarkSample,
    request_input: Any,
) -> BenchmarkRequestResult:
    started_at = time.perf_counter()
    raw = _send_http(args, request_input, max_new_tokens=args.max_new_tokens)
    latency_s = time.perf_counter() - started_at
    if args.backend == "vllm":
        return _parse_vllm_result(sample, request_input, raw, latency_s)
    return _parse_sglang_result(sample, str(request_input), raw, latency_s)


def _send_http(args: argparse.Namespace, request_input: Any, *, max_new_tokens: int) -> dict[str, Any]:
    if args.backend == "vllm":
        return _send_vllm(
            args.base_url,
            request_input,
            model=args.model,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            timeout_s=args.timeout_s,
            enable_thinking=args.enable_thinking,
        )
    return _send_sglang(
        args.base_url,
        str(request_input),
        max_new_tokens=max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        timeout_s=args.timeout_s,
    )


def _send_sglang(
    base_url: str,
    text: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "text": text,
        "sampling_params": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_new_tokens": max_new_tokens,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"{base_url.rstrip('/')}/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            raw_body = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"SGLang request failed with HTTP {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach SGLang endpoint {base_url}: {exc}") from exc
    raw = json.loads(raw_body)
    return raw if isinstance(raw, dict) else raw[0]


def _send_vllm(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    model: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    timeout_s: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "return_token_ids": True,
    }
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            raw_body = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM request failed with HTTP {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach vLLM endpoint {base_url}: {exc}") from exc
    return json.loads(raw_body)


def _parse_sglang_result(
    sample: BenchmarkSample,
    prompt: str,
    raw: dict[str, Any],
    latency_s: float,
) -> BenchmarkRequestResult:
    meta = raw.get("meta_info") or {}
    prompt_tokens = _optional_int(meta.get("prompt_tokens"))
    output_tokens = _optional_int(meta.get("completion_tokens"))
    total_tokens = (
        prompt_tokens + output_tokens
        if prompt_tokens is not None and output_tokens is not None
        else None
    )
    return BenchmarkRequestResult(
        prompt_id=sample.prompt_id,
        prompt=prompt,
        latency_s=latency_s,
        text=str(raw.get("text") or raw.get("generated_text") or ""),
        output_token_ids=_optional_token_ids(raw.get("output_ids")),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        meta_info=meta,
        raw_response=raw,
    )


def _parse_vllm_result(
    sample: BenchmarkSample,
    messages: list[dict[str, str]],
    raw: dict[str, Any],
    latency_s: float,
) -> BenchmarkRequestResult:
    choices = raw.get("choices") or []
    first_choice = choices[0] if choices else {}
    message = first_choice.get("message") or {}
    usage = raw.get("usage") or {}
    prompt_tokens = _optional_int(usage.get("prompt_tokens"))
    output_tokens = _optional_int(usage.get("completion_tokens"))
    total_tokens = _optional_int(usage.get("total_tokens"))
    return BenchmarkRequestResult(
        prompt_id=sample.prompt_id,
        prompt=json.dumps(messages, ensure_ascii=False),
        latency_s=latency_s,
        text=str(message.get("content") or first_choice.get("text") or ""),
        output_token_ids=_optional_token_ids(first_choice.get("token_ids")),
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        meta_info=usage,
        raw_response=raw,
    )


def _aggregate_http_results(
    results: list[BenchmarkRequestResult],
    *,
    wall_time_s: float,
    backend: str,
    dataset: str,
    num_prompts: int,
    concurrency: int,
) -> dict[str, Any]:
    latencies = [result.latency_s for result in results]
    output_tokens = _sum_optional(result.output_tokens for result in results)
    prompt_tokens = _sum_optional(result.prompt_tokens for result in results)
    total_tokens = _sum_optional(result.total_tokens for result in results)
    accept_lengths = [
        float(result.meta_info["spec_accept_length"])
        for result in results
        if result.meta_info and result.meta_info.get("spec_accept_length") is not None
    ]
    spec_verify_ct = _sum_optional(
        _optional_int(result.meta_info.get("spec_verify_ct"))
        for result in results
        if result.meta_info
    )
    return {
        "backend": backend,
        "dataset": dataset,
        "num_prompts": num_prompts,
        "concurrency": concurrency,
        "wall_time_s": wall_time_s,
        "latency_mean": statistics.fmean(latencies) if latencies else None,
        "latency_p50": _percentile(latencies, 50),
        "latency_p95": _percentile(latencies, 95),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "output_tps": output_tokens / wall_time_s if output_tokens is not None and wall_time_s > 0 else None,
        "total_tps": total_tokens / wall_time_s if total_tokens is not None and wall_time_s > 0 else None,
        "avg_accept_length": statistics.fmean(accept_lengths) if accept_lengths else None,
        "spec_verify_ct": spec_verify_ct,
    }


def _sum_optional(values) -> int | None:
    values_list = [value for value in values if value is not None]
    if not values_list:
        return None
    return int(sum(values_list))


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_token_ids(value: Any) -> list[int] | None:
    if value is None:
        return None
    return [int(token_id) for token_id in value]


_VLLM_SPEC_COUNTERS = {
    "num_drafts": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
}


def _fetch_vllm_spec_metrics(base_url: str, timeout_s: float) -> dict[str, float]:
    request = Request(f"{base_url.rstrip('/')}/metrics", method="GET")
    try:
        with urlopen(request, timeout=timeout_s) as response:
            metrics_text = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"vLLM metrics request failed with HTTP {exc.code}: {error_body}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"Could not reach vLLM metrics endpoint {base_url}: {exc}") from exc
    return _parse_prometheus_counters(metrics_text, _VLLM_SPEC_COUNTERS)


def _parse_prometheus_counters(
    metrics_text: str,
    counters: dict[str, str],
) -> dict[str, float]:
    totals = {key: 0.0 for key in counters}
    found: set[str] = set()
    names_to_keys = {name: key for key, name in counters.items()}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        metric_and_labels, separator, raw_value = line.partition(" ")
        if not separator:
            continue
        metric_name = metric_and_labels.partition("{")[0]
        key = names_to_keys.get(metric_name)
        if key is None:
            continue
        totals[key] += float(raw_value.split()[0])
        found.add(key)
    return {key: totals[key] for key in found}


def _add_vllm_spec_metrics(
    metrics: dict[str, Any],
    before: dict[str, float],
    after: dict[str, float],
) -> None:
    deltas = {
        key: max(0.0, after[key] - before[key])
        for key in _VLLM_SPEC_COUNTERS
        if key in before and key in after
    }
    num_drafts = deltas.get("num_drafts")
    accepted_tokens = deltas.get("accepted_tokens")
    metrics["spec_decode_num_drafts"] = _whole_number(num_drafts)
    metrics["spec_decode_draft_tokens"] = _whole_number(deltas.get("draft_tokens"))
    metrics["spec_decode_accepted_tokens"] = _whole_number(accepted_tokens)
    if num_drafts is not None and accepted_tokens is not None and num_drafts > 0:
        metrics["avg_accept_length"] = 1.0 + accepted_tokens / num_drafts
        metrics["spec_verify_ct"] = int(num_drafts)


def _whole_number(value: float | None) -> int | None:
    return None if value is None else int(value)


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = round((percentile / 100) * (len(ordered) - 1))
    return ordered[index]


def _default_output_dir(args: argparse.Namespace) -> Path:
    model_slug = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in args.model)
    return Path("outputs") / "benchmark" / f"{args.backend}_{args.dataset}_{model_slug}"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_results_jsonl(path: Path, results: list[BenchmarkRequestResult]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")


def _print_summary(metrics: dict[str, Any]) -> None:
    print("\n=== RexSpec Benchmark ===")
    print(f"Backend:       {metrics['backend']}")
    print(f"Dataset:       {metrics['dataset']}")
    print(f"Num prompts:   {metrics['num_prompts']}")
    print(f"Concurrency:   {metrics['concurrency']}")
    print(f"Wall time:     {_fmt(metrics.get('wall_time_s'))} s")
    print(f"Output tokens: {_fmt(metrics.get('output_tokens'))}")
    print(f"Output TPS:    {_fmt(metrics.get('output_tps'))} tok/s")
    print(f"Latency mean:  {_fmt(metrics.get('latency_mean'))} s")
    print(f"Latency p50:   {_fmt(metrics.get('latency_p50'))} s")
    print(f"Latency p95:   {_fmt(metrics.get('latency_p95'))} s")
    # Accept-length key differs by backend: HTTP path uses "avg_accept_length",
    # the transformers EvalMetrics path uses "avg_acceptance_length".
    accept_length = metrics.get("avg_accept_length")
    if accept_length is None:
        accept_length = metrics.get("avg_acceptance_length")
    if accept_length is not None:
        print(f"Accept length: {_fmt(accept_length)}")
    if metrics.get("spec_verify_ct") is not None:
        print(f"Spec verify:   {metrics['spec_verify_ct']}")


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


if __name__ == "__main__":
    main()
