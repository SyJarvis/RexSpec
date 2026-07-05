"""Evaluation data catalog and loader."""

from __future__ import annotations

import json
import os
import random
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from rexspec.config.schema import BenchmarkConfig


@dataclass(slots=True)
class BenchmarkReference:
    answer: str | None = None
    solution: str | None = None
    canonical_solution: str | None = None
    test_cases: Any | None = None
    entry_point: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BenchmarkSample:
    prompt_id: str
    prompt: str
    messages: list[dict[str, str]]
    reference: BenchmarkReference | None = None
    answer: str | None = None
    task_type: str = "unknown"
    dataset_name: str = "unknown"
    subset: str | None = None
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    name: str
    source: str
    source_type: str
    split: str | None
    task_type: str
    format: Callable[[dict[str, Any]], str | list[str]]
    subset: str | None = None
    allowed_files: tuple[str, ...] = ()


LIVE_CODE_BENCH_BASE = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main"


DATASETS: dict[str, DatasetSpec] = {
    "gsm8k": DatasetSpec("gsm8k", "openai/gsm8k", "huggingface", "test", "math", lambda x: f"{x['question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}.", subset="main"),
    "math500": DatasetSpec("math500", "HuggingFaceH4/MATH-500", "huggingface", "test", "math", lambda x: f"{x['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."),
    "aime24": DatasetSpec("aime24", "HuggingFaceH4/aime_2024", "huggingface", "train", "math", lambda x: f"{x['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."),
    "aime25": DatasetSpec("aime25", "MathArena/aime_2025", "huggingface", "train", "math", lambda x: f"{x['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."),
    "humaneval": DatasetSpec("humaneval", "openai/openai_humaneval", "huggingface", "test", "code", lambda x: "Write a solution to the following problem and make sure that it passes the tests:\n```python\n{prompt}\n```".format(**x)),
    "mbpp": DatasetSpec("mbpp", "google-research-datasets/mbpp", "huggingface", "test", "code", lambda x: x.get("prompt") or x.get("text") or "", subset="sanitized"),
    "livecodebench": DatasetSpec("livecodebench", LIVE_CODE_BENCH_BASE, "url_jsonl", None, "code", lambda x: _format_livecodebench(x), allowed_files=("test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl")),
    "swe-bench": DatasetSpec("swe-bench", "princeton-nlp/SWE-bench_Lite", "huggingface", "test", "patch", lambda x: "Problem Statement:\n{problem_statement}\nPlease fix the issue described above.".format(**x)),
    "mt-bench": DatasetSpec("mt-bench", "HuggingFaceH4/mt_bench_prompts", "huggingface", "train", "chat", lambda x: x.get("prompt") or x.get("turns") or []),
    "alpaca": DatasetSpec("alpaca", "tatsu-lab/alpaca", "huggingface", "train", "instruction", lambda x: f"{x['instruction']}\n\nInput:\n{x['input']}" if x.get("input") else x["instruction"]),
}


def list_dataset_specs() -> list[DatasetSpec]:
    return [DATASETS[name] for name in sorted(DATASETS)]


def get_dataset_spec(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError:
        supported = ", ".join(sorted(DATASETS))
        raise ValueError(f"Unsupported benchmark dataset {name!r}. Supported: {supported}.") from None


def register_dataset(spec: DatasetSpec, *, replace: bool = False) -> None:
    if not replace and spec.name in DATASETS:
        raise ValueError(f"Dataset {spec.name!r} is already registered.")
    DATASETS[spec.name] = spec


def load_benchmark(config: BenchmarkConfig, *, seed: int = 42) -> list[BenchmarkSample]:
    rows, spec, split, subset = _load_rows(config)
    samples = [
        _row_to_sample(row, idx=idx, config=config, spec=spec, split=split, subset=subset)
        for idx, row in enumerate(rows)
    ]
    if config.shuffle:
        random.Random(seed).shuffle(samples)
    if config.max_samples is not None:
        samples = samples[: config.max_samples]
    return samples


def load_url_jsonl(url: str, *, cache_dir: str | Path) -> list[dict[str, Any]]:
    cache_path = _cached_url_path(url, cache_dir)
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url) as response:
            cache_path.write_bytes(response.read())
    return _load_jsonl(cache_path)


def adapt_row(
    row: dict[str, Any],
    *,
    idx: int,
    dataset_name: str,
    task_type: str = "unknown",
    split: str | None = None,
    subset: str | None = None,
    prompt_field: str | None = None,
    reference_field: str | None = None,
) -> BenchmarkSample:
    config = BenchmarkConfig(
        name=dataset_name,
        task_type=task_type,
        prompt_field=prompt_field,
        reference_field=reference_field,
    )
    spec = DATASETS.get(
        dataset_name,
        DatasetSpec(dataset_name, "", "local_jsonl", split, task_type, lambda x: _generic_prompt(x, prompt_field)),
    )
    return _row_to_sample(row, idx=idx, config=config, spec=spec, split=split, subset=subset)


def _load_rows(config: BenchmarkConfig) -> tuple[list[dict[str, Any]], DatasetSpec, str | None, str | None]:
    if config.path is not None:
        spec = DatasetSpec(
            config.name,
            config.path,
            "local_jsonl",
            config.split,
            config.task_type or "unknown",
            lambda x: _generic_prompt(x, config.prompt_field),
        )
        return _load_jsonl(Path(config.path)), spec, config.split, config.subset

    if config.url is not None:
        spec = DatasetSpec(
            config.name,
            config.url,
            "url_jsonl",
            config.split,
            config.task_type or "unknown",
            lambda x: _generic_prompt(x, config.prompt_field),
        )
        return load_url_jsonl(config.url, cache_dir=_cache_dir(config) / "url_jsonl"), spec, config.split, config.subset

    base = get_dataset_spec(config.name)
    split = config.split or base.split
    subset = config.subset or config.config_name or base.subset
    spec = DatasetSpec(
        base.name,
        base.source,
        config.source or base.source_type,
        split,
        config.task_type or base.task_type,
        base.format,
        subset=subset,
        allowed_files=base.allowed_files,
    )

    if spec.source_type == "huggingface":
        return _load_huggingface(spec.source, split=split, subset=subset, cache_dir=_cache_dir(config) / "huggingface"), spec, split, subset
    if spec.source_type == "url_jsonl":
        return load_url_jsonl(_url_for(config, spec), cache_dir=_cache_dir(config) / "url_jsonl"), spec, split, subset
    raise ValueError(f"Unsupported dataset source_type={spec.source_type!r}.")


def _row_to_sample(
    row: dict[str, Any],
    *,
    idx: int,
    config: BenchmarkConfig,
    spec: DatasetSpec,
    split: str | None,
    subset: str | None,
) -> BenchmarkSample:
    prompt_value = spec.format(row)
    if isinstance(prompt_value, list):
        turns = [str(turn) for turn in prompt_value]
        prompt = "\n\n".join(turns)
        messages = [{"role": "user", "content": turn} for turn in turns]
    else:
        prompt = str(prompt_value)
        messages = [{"role": "user", "content": prompt}]

    answer = _answer(row, config.reference_field, spec.name)
    metadata = dict(row.get("metadata") or {})
    metadata.setdefault("dataset", spec.name)
    return BenchmarkSample(
        prompt_id=_prompt_id(row, idx=idx, dataset_name=spec.name),
        prompt=prompt,
        messages=messages,
        reference=_reference(row, answer=answer, dataset_name=spec.name),
        answer=answer,
        task_type=spec.task_type,
        dataset_name=spec.name,
        subset=subset,
        split=split,
        metadata=metadata,
    )


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_huggingface(
    path: str,
    *,
    split: str | None,
    subset: str | None,
    cache_dir: Path,
) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Loading HuggingFace datasets requires the `datasets` package.") from exc

    args = [path]
    if subset is not None:
        args.append(subset)
    dataset = load_dataset(*args, split=split, cache_dir=str(cache_dir))
    return [dict(row) for row in dataset]


def _cache_dir(config: BenchmarkConfig) -> Path:
    return Path(config.cache_dir or os.environ.get("REXSPEC_DATASET_CACHE") or Path.cwd() / "cache" / "datasets")


def _url_for(config: BenchmarkConfig, spec: DatasetSpec) -> str:
    if config.url is not None:
        return config.url
    filename = config.file or (spec.allowed_files[0] if spec.allowed_files else None)
    if filename is None:
        return spec.source
    if spec.allowed_files and filename not in spec.allowed_files:
        raise ValueError(f"Dataset {spec.name!r} file must be one of: {', '.join(spec.allowed_files)}.")
    return f"{spec.source.rstrip('/')}/{filename}"


def _cached_url_path(url: str, cache_dir: str | Path) -> Path:
    parsed = urllib.parse.urlparse(url)
    safe_netloc = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in parsed.netloc)
    safe_path = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in parsed.path.strip("/"))
    return Path(cache_dir) / safe_netloc / (safe_path or "data.jsonl")


def _prompt_id(row: dict[str, Any], *, idx: int, dataset_name: str) -> str:
    return str(
        row.get("id")
        or row.get("prompt_id")
        or row.get("task_id")
        or row.get("question_id")
        or row.get("problem_id")
        or f"{dataset_name}-{idx:06d}"
    )


def _generic_prompt(row: dict[str, Any], prompt_field: str | None) -> str:
    if "messages" in row:
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in row["messages"])
    if "turns" in row:
        return "\n\n".join(str(turn) for turn in row["turns"])
    field = prompt_field or _first_present(row, ["prompt", "question", "text", "instruction", "problem"])
    return str(row.get(field) or "") if field else ""


def _answer(row: dict[str, Any], reference_field: str | None, dataset_name: str) -> str | None:
    key = reference_field or _first_present(row, ["answer", "target", "output", "completion", "solution"])
    if key is None or row.get(key) is None:
        return None
    answer = str(row[key])
    if dataset_name == "gsm8k" and "####" in answer:
        return answer.rsplit("####", 1)[1].strip()
    return answer


def _reference(row: dict[str, Any], *, answer: str | None, dataset_name: str) -> BenchmarkReference:
    if dataset_name == "gsm8k":
        return BenchmarkReference(answer=answer, solution=row.get("answer"))
    if dataset_name == "humaneval":
        return BenchmarkReference(
            answer=answer,
            canonical_solution=row.get("canonical_solution"),
            test_cases=row.get("test"),
            entry_point=row.get("entry_point"),
        )
    if dataset_name == "mbpp":
        return BenchmarkReference(answer=answer, canonical_solution=row.get("code"), test_cases=row.get("test_list"))
    return BenchmarkReference(answer=answer, solution=row.get("solution"))


def _first_present(row: dict[str, Any], keys: list[str]) -> str | None:
    for key in keys:
        if key in row:
            return key
    return None


def _format_livecodebench(row: dict[str, Any]) -> str:
    system_prompt = (
        "You are an expert Python programmer. You will be given a question (problem specification) "
        "and will generate a correct Python program that matches the specification and passes all tests. "
        "You will NOT return anything except for the program"
    )
    question_block = f"### Question:\n{row['question_content']}"
    if row.get("starter_code"):
        format_message = "### Format: Use the following code structure:"
        code_block = f"```python\n{row['starter_code']}\n```"
    else:
        format_message = "### Format: Write your code in the following format:"
        code_block = "```python\n# YOUR CODE HERE\n```"
    return f"{system_prompt}\n\n{question_block}\n\n{format_message}\n{code_block}\n\n### Answer: (use the provided format with backticks)"


__all__ = [
    "BenchmarkReference",
    "BenchmarkSample",
    "DATASETS",
    "DatasetSpec",
    "adapt_row",
    "get_dataset_spec",
    "list_dataset_specs",
    "load_benchmark",
    "load_url_jsonl",
    "register_dataset",
]
