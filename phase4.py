from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, parse, request


JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class ProviderSettings:
    provider: str
    model: str
    api_key: str | None
    base_url: str | None
    temperature: float
    max_output_tokens: int
    timeout_seconds: int
    retry_count: int
    retry_backoff_seconds: float


@dataclass(frozen=True)
class PredictionRow:
    bundle_id: int
    user_id: int
    item_id: int
    movie_title: str
    candidate_type: str
    ground_truth_label: int
    is_target_positive: int
    predicted_label: int | None
    confidence: float | None
    predicted_rank: int | None
    raw_output: str | None
    error: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4: Run LLM inference on Phase 3 prompt payloads using OpenAI-compatible, Gemini, or Hugging Face APIs."
    )
    parser.add_argument(
        "--phase3-dir",
        type=Path,
        default=Path("phase3_outputs"),
        help="Directory containing prompt_requests.jsonl from Phase 3.",
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=Path("phase2_outputs"),
        help="Directory containing eval_bundles.jsonl from Phase 2.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase4_outputs"),
        help="Directory where inference outputs will be written.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "gemini", "huggingface"],
        help="API provider to call.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="Model name to use for inference.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key value. If omitted, an environment variable is used.",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default=None,
        help="Environment variable name for the API key. Defaults depend on provider.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Override the provider base URL. Useful for proxies or custom gateways.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for the model.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=1200,
        help="Maximum output tokens for the model.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="HTTP timeout per request.",
    )
    parser.add_argument(
        "--retry-count",
        type=int,
        default=2,
        help="Number of retries for transient API failures.",
    )
    parser.add_argument(
        "--retry-backoff-seconds",
        type=float,
        default=2.0,
        help="Base backoff between retries.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit on number of bundles to process. 0 means all bundles.",
    )
    parser.add_argument(
        "--candidate-chunk-size",
        type=int,
        default=20,
        help="Number of candidates to include in each inference request for a bundle.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write request metadata and skip actual API calls.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_phase2_bundles(phase2_dir: Path) -> dict[int, dict[str, Any]]:
    bundles_path = phase2_dir / "eval_bundles.jsonl"
    if not bundles_path.exists():
        raise FileNotFoundError("Missing eval_bundles.jsonl in --phase2-dir.")
    bundles = load_jsonl(bundles_path)
    return {int(bundle["bundle_id"]): bundle for bundle in bundles}


def load_prompt_requests(phase3_dir: Path, limit: int) -> list[dict[str, Any]]:
    requests_path = phase3_dir / "prompt_requests.jsonl"
    if not requests_path.exists():
        raise FileNotFoundError("Missing prompt_requests.jsonl in --phase3-dir.")
    requests = load_jsonl(requests_path)
    if limit > 0:
        return requests[:limit]
    return requests


def resolve_api_key(provider: str, explicit_key: str | None, explicit_env: str | None) -> tuple[str | None, str | None]:
    if explicit_key:
        return explicit_key, "cli"

    default_env = {
        "openai": "OPENAI_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "huggingface": "HF_TOKEN",
    }[provider]
    env_name = explicit_env or default_env
    api_key = os.getenv(env_name)
    return api_key, env_name


def resolve_base_url(provider: str, explicit_base_url: str | None) -> str:
    if explicit_base_url:
        return explicit_base_url
    if provider == "openai":
        return "https://api.openai.com/v1/chat/completions"
    if provider == "gemini":
        return "https://generativelanguage.googleapis.com/v1beta"
    return "https://router.huggingface.co/v1/chat/completions"


def build_huggingface_payload(messages: list[dict[str, str]], settings: ProviderSettings) -> dict[str, Any]:
    return {
        "model": settings.model,
        "messages": messages,
        "max_tokens": settings.max_output_tokens,
        "temperature": settings.temperature,
        "response_format": {"type": "json_object"},
    }


def split_user_prompt_sections(user_message: str) -> tuple[str, str]:
    marker = "Candidate movies:\n"
    task_marker = "\n\nTask:\n"
    start = user_message.find(marker)
    end = user_message.find(task_marker)
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Unexpected prompt format: could not locate candidate and task sections.")
    prefix = user_message[: start + len(marker)]
    suffix = user_message[end:]
    return prefix, suffix


def render_candidate_block(items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        lines.append(
            f"{index}. item_id={item['item_id']} | title={item['movie_title']} | source={item['candidate_type']}"
        )
    return "\n".join(lines)


def build_chunk_messages(
    messages: list[dict[str, str]],
    chunk_items: list[dict[str, Any]],
    chunk_index: int,
    chunk_total: int,
) -> list[dict[str, str]]:
    system_message, user_message = extract_text_from_messages(messages)
    prefix, suffix = split_user_prompt_sections(user_message)
    chunk_count_line = f"\n\nThere are {len(chunk_items)} candidate movies in this chunk ({chunk_index}/{chunk_total})."
    rebuilt_user_message = prefix + render_candidate_block(chunk_items) + chunk_count_line + suffix[suffix.find("\n\nTask:\n") :]
    rebuilt_messages = []
    if system_message:
        rebuilt_messages.append({"role": "system", "content": system_message})
    rebuilt_messages.append({"role": "user", "content": rebuilt_user_message})
    return rebuilt_messages


def chunk_list(items: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    if chunk_size < 1:
        raise ValueError("--candidate-chunk-size must be >= 1.")
    return [items[index : index + chunk_size] for index in range(0, len(items), chunk_size)]


def extract_retry_delay_seconds(error_message: str) -> float | None:
    match = re.search(r'"retryDelay"\s*:\s*"([0-9]+(?:\.[0-9]+)?)s"', error_message)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def build_provider_settings(args: argparse.Namespace) -> ProviderSettings:
    api_key, _ = resolve_api_key(args.provider, args.api_key, args.api_key_env)
    return ProviderSettings(
        provider=args.provider,
        model=args.model,
        api_key=api_key,
        base_url=resolve_base_url(args.provider, args.base_url),
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        timeout_seconds=args.timeout_seconds,
        retry_count=args.retry_count,
        retry_backoff_seconds=args.retry_backoff_seconds,
    )


def extract_text_from_messages(messages: list[dict[str, str]]) -> tuple[str, str]:
    system_message = ""
    user_message = ""
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "system":
            system_message = content
        elif role == "user":
            user_message = content
    return system_message, user_message


def build_openai_payload(messages: list[dict[str, str]], settings: ProviderSettings) -> dict[str, Any]:
    return {
        "model": settings.model,
        "messages": messages,
        "temperature": settings.temperature,
        "max_tokens": settings.max_output_tokens,
        "response_format": {"type": "json_object"},
    }


def build_gemini_payload(messages: list[dict[str, str]], settings: ProviderSettings) -> dict[str, Any]:
    system_message, user_message = extract_text_from_messages(messages)
    payload: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_message}],
            }
        ],
        "generationConfig": {
            "temperature": settings.temperature,
            "maxOutputTokens": settings.max_output_tokens,
            "responseMimeType": "application/json",
        },
    }
    if system_message:
        payload["systemInstruction"] = {
            "parts": [{"text": system_message}],
        }
    return payload


def provider_endpoint_and_headers(settings: ProviderSettings) -> tuple[str, dict[str, str]]:
    if settings.provider == "openai":
        if not settings.api_key:
            raise EnvironmentError("Missing OpenAI API key. Set OPENAI_API_KEY or pass --api-key.")
        return (
            settings.base_url or "https://api.openai.com/v1/chat/completions",
            {
                "Authorization": f"Bearer {settings.api_key}",
                "Content-Type": "application/json",
            },
        )

    if settings.provider == "gemini":
        if not settings.api_key:
            raise EnvironmentError("Missing Gemini API key. Set GEMINI_API_KEY or pass --api-key.")

        base_url = settings.base_url or "https://generativelanguage.googleapis.com/v1beta"
        endpoint = f"{base_url}/models/{parse.quote(settings.model, safe='')}:generateContent?key={parse.quote(settings.api_key)}"
        return endpoint, {"Content-Type": "application/json"}

    if not settings.api_key:
        raise EnvironmentError("Missing Hugging Face API token. Set HF_TOKEN or pass --api-key.")

    endpoint = settings.base_url or "https://router.huggingface.co/v1/chat/completions"
    return (
        endpoint,
        {
            "Authorization": f"Bearer {settings.api_key}",
            "Content-Type": "application/json",
        },
    )


def send_json_request(url: str, headers: dict[str, str], payload: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(url=url, data=data, headers=headers, method="POST")
    with request.urlopen(req, timeout=timeout_seconds) as response:
        body = response.read().decode("utf-8")
        return json.loads(body)


def format_http_error(exc: error.HTTPError) -> str:
    detail = ""
    try:
        raw = exc.read()
        if raw:
            detail = raw.decode("utf-8", errors="replace").strip()
    except Exception:
        detail = ""

    base = f"HTTP Error {exc.code}: {exc.reason}"
    if detail:
        return f"{base} | {detail}"
    return base


def extract_openai_text(response_json: dict[str, Any]) -> str:
    choices = response_json.get("choices", [])
    if not choices:
        raise ValueError("OpenAI response missing choices.")
    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("OpenAI response content is not a string.")
    return content


def extract_gemini_text(response_json: dict[str, Any]) -> str:
    candidates = response_json.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini response missing candidates.")
    content = candidates[0].get("content", {})
    parts = content.get("parts", [])
    texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
    text = "".join(texts).strip()
    if not text:
        raise ValueError("Gemini response did not include text content.")
    return text


def extract_huggingface_text(response_json: Any) -> str:
    if isinstance(response_json, dict):
        if "error" in response_json:
            raise ValueError(f"Hugging Face API error: {response_json['error']}")

        choices = response_json.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            content = message.get("content")
            if isinstance(content, str):
                return content

        if isinstance(response_json.get("generated_text"), str):
            return str(response_json["generated_text"])

    if isinstance(response_json, list) and response_json:
        first = response_json[0]
        if isinstance(first, dict):
            for key in ("generated_text", "summary_text", "text"):
                if isinstance(first.get(key), str):
                    return str(first[key])

    raise ValueError("Hugging Face response did not include generated text.")


def normalize_json_text(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    match = JSON_OBJECT_RE.search(stripped)
    if match:
        return match.group(0)
    return stripped


def parse_ranked_candidates(text: str) -> list[dict[str, Any]]:
    try:
        normalized = normalize_json_text(text)
        payload = json.loads(normalized)
        ranked = payload.get("ranked_candidates")
        if not isinstance(ranked, list):
            raise ValueError("Response JSON did not contain ranked_candidates list.")
        parsed_rows: list[dict[str, Any]] = []
        for rank_index, item in enumerate(ranked, start=1):
            if not isinstance(item, dict):
                continue
            parsed_rows.append(
                {
                    "item_id": int(item["item_id"]),
                    "predicted_label": int(item["predicted_label"]),
                    "confidence": float(item["confidence"]),
                    "predicted_rank": rank_index,
                }
            )
        return parsed_rows
    except (ValueError, json.JSONDecodeError, KeyError, TypeError):
        pass

    # Fallback: extract candidates from semi-structured text when models return
    # explanatory prose or malformed JSON.
    pattern = re.compile(
        r"[\"']item_id[\"']\s*:\s*(\d+)"
        r".*?[\"']predicted_label[\"']\s*:\s*([01])"
        r".*?[\"']confidence[\"']\s*:\s*([0-9]*\.?[0-9]+)",
        re.DOTALL,
    )
    matches = pattern.findall(text)
    if not matches:
        raise ValueError("Could not parse ranked_candidates from model output.")

    parsed_rows = []
    for rank_index, (item_id, predicted_label, confidence) in enumerate(matches, start=1):
        parsed_rows.append(
            {
                "item_id": int(item_id),
                "predicted_label": int(predicted_label),
                "confidence": float(confidence),
                "predicted_rank": rank_index,
            }
        )
    return parsed_rows


def call_provider(
    request_record: dict[str, Any], settings: ProviderSettings, dry_run: bool
) -> tuple[str | None, list[dict[str, Any]] | None, str | None]:
    if dry_run:
        return None, None, None

    messages = request_record["messages"]
    if settings.provider == "openai":
        endpoint, headers = provider_endpoint_and_headers(settings)
        payload = build_openai_payload(messages, settings)
        response_json = send_json_request(endpoint, headers, payload, settings.timeout_seconds)
        raw_text = extract_openai_text(response_json)
        return raw_text, parse_ranked_candidates(raw_text), None

    if settings.provider == "gemini":
        endpoint, headers = provider_endpoint_and_headers(settings)
        payload = build_gemini_payload(messages, settings)
        response_json = send_json_request(endpoint, headers, payload, settings.timeout_seconds)
        raw_text = extract_gemini_text(response_json)
        return raw_text, parse_ranked_candidates(raw_text), None

    endpoint, headers = provider_endpoint_and_headers(settings)
    payload = build_huggingface_payload(messages, settings)
    response_json = send_json_request(endpoint, headers, payload, settings.timeout_seconds)
    raw_text = extract_huggingface_text(response_json)
    return raw_text, parse_ranked_candidates(raw_text), None


def infer_bundle_candidates(
    request_record: dict[str, Any],
    bundle: dict[str, Any],
    settings: ProviderSettings,
    chunk_size: int,
    dry_run: bool,
) -> tuple[str | None, list[dict[str, Any]] | None, str | None]:
    if dry_run:
        return None, None, None

    items = list(bundle["items"])
    chunks = chunk_list(items, chunk_size)
    all_ranked: list[dict[str, Any]] = []
    raw_outputs: list[str] = []
    error_messages: list[str] = []

    for chunk_index, chunk_items in enumerate(chunks, start=1):
        chunk_request = dict(request_record)
        chunk_request["messages"] = build_chunk_messages(
            request_record["messages"],
            chunk_items,
            chunk_index,
            len(chunks),
        )
        chunk_request["bundle_size"] = len(chunk_items)
        chunk_request["candidate_chunk_index"] = chunk_index
        chunk_request["candidate_chunk_total"] = len(chunks)

        chunk_error: str | None = None
        for attempt in range(settings.retry_count + 1):
            try:
                raw_text, ranked_candidates, error_message = call_provider(
                    request_record=chunk_request,
                    settings=settings,
                    dry_run=False,
                )
                if raw_text:
                    raw_outputs.append(raw_text)
                if ranked_candidates:
                    all_ranked.extend(ranked_candidates)
                if error_message:
                    chunk_error = error_message
                break
            except error.HTTPError as exc:
                error_message = format_http_error(exc)
                retry_delay = extract_retry_delay_seconds(error_message)
                if exc.code in (429, 503) and attempt < settings.retry_count:
                    time.sleep((retry_delay or settings.retry_backoff_seconds) + settings.retry_backoff_seconds)
                    continue
                chunk_error = error_message
                break
            except (error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
                chunk_error = str(exc)
                break

        if chunk_error:
            error_messages.append(chunk_error)

    scored_ids = {int(item["item_id"]) for item in all_ranked}
    missing_items = [item for item in items if int(item["item_id"]) not in scored_ids]

    for missing_item in missing_items:
        singleton_request = dict(request_record)
        singleton_request["messages"] = build_chunk_messages(
            request_record["messages"],
            [missing_item],
            1,
            1,
        )
        singleton_request["bundle_size"] = 1
        try:
            raw_text, ranked_candidates, error_message = call_provider(
                request_record=singleton_request,
                settings=settings,
                dry_run=False,
            )
            if raw_text:
                raw_outputs.append(raw_text)
            if ranked_candidates:
                all_ranked.extend(ranked_candidates)
            if error_message:
                error_messages.append(error_message)
        except error.HTTPError as exc:
            error_messages.append(format_http_error(exc))
        except (error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            error_messages.append(str(exc))

    combined_raw_output = "\n\n".join(raw_outputs) if raw_outputs else None
    combined_error = "; ".join(dict.fromkeys(error_messages)) if error_messages else None
    return combined_raw_output, all_ranked, combined_error


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_csv(path: Path, rows: list[PredictionRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "bundle_id",
        "user_id",
        "item_id",
        "movie_title",
        "candidate_type",
        "ground_truth_label",
        "is_target_positive",
        "predicted_label",
        "confidence",
        "predicted_rank",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "bundle_id": row.bundle_id,
                    "user_id": row.user_id,
                    "item_id": row.item_id,
                    "movie_title": row.movie_title,
                    "candidate_type": row.candidate_type,
                    "ground_truth_label": row.ground_truth_label,
                    "is_target_positive": row.is_target_positive,
                    "predicted_label": row.predicted_label if row.predicted_label is not None else "",
                    "confidence": row.confidence if row.confidence is not None else "",
                    "predicted_rank": row.predicted_rank if row.predicted_rank is not None else "",
                    "error": row.error or "",
                }
            )


def combine_predictions(
    request_record: dict[str, Any],
    bundle: dict[str, Any],
    raw_text: str | None,
    ranked_candidates: list[dict[str, Any]] | None,
    error_message: str | None,
) -> tuple[dict[str, Any], list[PredictionRow]]:
    if ranked_candidates is None:
        ranked_candidates = []

    ranked_lookup = {int(item["item_id"]): item for item in ranked_candidates}
    rows: list[PredictionRow] = []
    for item in bundle["items"]:
        item_id = int(item["item_id"])
        ranked = ranked_lookup.get(item_id)
        rows.append(
            PredictionRow(
                bundle_id=int(bundle["bundle_id"]),
                user_id=int(bundle["user_id"]),
                item_id=item_id,
                movie_title=str(item["movie_title"]),
                candidate_type=str(item["candidate_type"]),
                ground_truth_label=int(item["ground_truth_label"]),
                is_target_positive=int(item["is_target_positive"]),
                predicted_label=int(ranked["predicted_label"]) if ranked else None,
                confidence=float(ranked["confidence"]) if ranked else None,
                predicted_rank=int(ranked["predicted_rank"]) if ranked else None,
                raw_output=raw_text,
                error=error_message,
            )
        )

    bundle_result = {
        **request_record,
        "raw_output": raw_text,
        "parsed_ranked_candidates": ranked_candidates,
        "error": error_message,
    }
    return bundle_result, rows


def summarize(bundle_results: list[dict[str, Any]], prediction_rows: list[PredictionRow], dry_run: bool) -> None:
    bundles = len(bundle_results)
    users = {int(row.user_id) for row in prediction_rows}
    scored_rows = sum(1 for row in prediction_rows if row.predicted_label is not None)
    errors = sum(1 for row in prediction_rows if row.error)
    mode = "dry-run" if dry_run else "inference"
    print("Phase 4 complete")
    print(f"Mode: {mode}")
    print(f"Bundles processed: {bundles}")
    print(f"Users covered: {len(users)}")
    print(f"Scored candidate rows: {scored_rows}")
    print(f"Rows with errors: {errors}")


def main() -> None:
    args = parse_args()
    settings = build_provider_settings(args)
    request_records = load_prompt_requests(args.phase3_dir, args.limit)
    bundles_by_id = load_phase2_bundles(args.phase2_dir)

    bundle_results: list[dict[str, Any]] = []
    prediction_rows: list[PredictionRow] = []

    for request_record in request_records:
        bundle_id = int(request_record["bundle_id"])
        bundle = bundles_by_id.get(bundle_id)
        if bundle is None:
            raise KeyError(f"Could not find bundle {bundle_id} in Phase 2 outputs.")

        raw_text: str | None = None
        ranked_candidates: list[dict[str, Any]] | None = None
        error_message: str | None = None

        raw_text, ranked_candidates, error_message = infer_bundle_candidates(
            request_record=request_record,
            bundle=bundle,
            settings=settings,
            chunk_size=args.candidate_chunk_size,
            dry_run=args.dry_run,
        )

        bundle_result, rows = combine_predictions(
            request_record=request_record,
            bundle=bundle,
            raw_text=raw_text,
            ranked_candidates=ranked_candidates,
            error_message=error_message,
        )
        bundle_results.append(bundle_result)
        prediction_rows.extend(rows)

        if not args.dry_run:
            time.sleep(0.01)

    output_dir = args.output_dir
    write_jsonl(output_dir / "bundle_results.jsonl", bundle_results)
    write_csv(output_dir / "candidate_predictions.csv", prediction_rows)
    write_jsonl(
        output_dir / "request_log.jsonl",
        [
            {
                "request_id": record["request_id"],
                "bundle_id": record["bundle_id"],
                "provider": record["provider"],
                "model": record["model"],
                "status": "dry_run" if args.dry_run else "completed",
            }
            for record in bundle_results
        ],
    )

    summarize(bundle_results, prediction_rows, args.dry_run)


if __name__ == "__main__":
    main()
