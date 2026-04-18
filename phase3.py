from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class UserContext:
    user_id: int
    age: int | None
    gender: str | None
    occupation: str | None
    liked_history_titles: list[str]


@dataclass(frozen=True)
class PromptSettings:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    max_history_titles: int
    output_format: str


SYSTEM_PROMPT = (
    "You are a movie recommendation model. "
    "Your job is to score candidate movies for a user using only the provided profile and history. "
    "Ratings are binarized: 1 means the user would likely like the movie, 0 means they would not. "
    "Return strictly valid JSON and do not include any extra commentary."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Build provider-neutral LLM prompts for MovieLens evaluation bundles."
    )
    parser.add_argument(
        "--phase1-dir",
        type=Path,
        default=Path("phase1_outputs"),
        help="Directory containing Phase 1 outputs.",
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=Path("phase2_outputs"),
        help="Directory containing Phase 2 outputs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase3_outputs"),
        help="Directory where Phase 3 prompt artifacts will be written.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="openai_compatible",
        choices=["openai_compatible", "ollama"],
        help="Backend family the prompt payload is intended for.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="Model name to record in the prompt payloads.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature to include in request metadata.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1200,
        help="Maximum output tokens to include in request metadata.",
    )
    parser.add_argument(
        "--max-history-titles",
        type=int,
        default=30,
        help="Maximum number of liked history titles to show in the prompt.",
    )
    parser.add_argument(
        "--bundle-limit",
        type=int,
        default=0,
        help="Optional cap on the number of bundles to process. 0 means no cap.",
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


def load_phase1_user_contexts(phase1_dir: Path) -> dict[int, UserContext]:
    context_path = phase1_dir / "user_context_history_positive.jsonl"
    contexts: dict[int, UserContext] = {}
    if not context_path.exists():
        raise FileNotFoundError(
            "Missing user_context_history_positive.jsonl in --phase1-dir."
        )

    with context_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            user_id = int(payload["user_id"])
            titles = [str(title) for title in payload.get("liked_history_titles", [])]
            contexts[user_id] = UserContext(
                user_id=user_id,
                age=None,
                gender=None,
                occupation=None,
                liked_history_titles=titles,
            )
    return contexts


def load_phase1_profiles(phase1_dir: Path) -> dict[int, dict[str, Any]]:
    history_path = phase1_dir / "history.csv"
    if not history_path.exists():
        raise FileNotFoundError("Missing history.csv in --phase1-dir.")

    profiles: dict[int, dict[str, Any]] = {}
    with history_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_id = int(row["user_id"])
            if user_id in profiles:
                continue
            profiles[user_id] = {
                "age": int(row["age"]) if row.get("age") else None,
                "gender": row.get("gender") or None,
                "occupation": row.get("occupation") or None,
            }
    return profiles


def load_phase2_bundles(phase2_dir: Path, bundle_limit: int) -> list[dict[str, Any]]:
    bundles_path = phase2_dir / "eval_bundles.jsonl"
    if not bundles_path.exists():
        raise FileNotFoundError("Missing eval_bundles.jsonl in --phase2-dir.")

    bundles = load_jsonl(bundles_path)
    if bundle_limit > 0:
        return bundles[:bundle_limit]
    return bundles


def merge_user_contexts(
    contexts: dict[int, UserContext], profiles: dict[int, dict[str, Any]]
) -> dict[int, UserContext]:
    merged: dict[int, UserContext] = {}
    for user_id, context in contexts.items():
        profile = profiles.get(user_id, {})
        merged[user_id] = UserContext(
            user_id=user_id,
            age=profile.get("age"),
            gender=profile.get("gender"),
            occupation=profile.get("occupation"),
            liked_history_titles=context.liked_history_titles,
        )
    return merged


def format_user_context(context: UserContext, max_history_titles: int) -> str:
    history_titles = context.liked_history_titles[:max_history_titles]
    profile_bits: list[str] = [f"user_id: {context.user_id}"]
    if context.age is not None:
        profile_bits.append(f"age: {context.age}")
    if context.gender:
        profile_bits.append(f"gender: {context.gender}")
    if context.occupation:
        profile_bits.append(f"occupation: {context.occupation}")

    history_lines = "\n".join(f"- {title}" for title in history_titles)
    if not history_lines:
        history_lines = "- no positive history available"

    return (
        "User profile:\n"
        + "\n".join(profile_bits)
        + "\n\nLiked history titles (most recent/important first):\n"
        + history_lines
    )


def format_candidates(items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        lines.append(
            f"{index}. item_id={item['item_id']} | title={item['movie_title']} | source={item['candidate_type']}"
        )
    return "\n".join(lines)


def build_messages(bundle: dict[str, Any], user_context: UserContext, settings: PromptSettings) -> list[dict[str, str]]:
    candidate_count = len(bundle["items"])
    user_block = format_user_context(user_context, settings.max_history_titles)
    candidate_block = format_candidates(bundle["items"])

    user_prompt = f"""Please score the candidate movies for this user.

{user_block}

Candidate movies:
{candidate_block}

Task:
- Return a JSON object with a key named "ranked_candidates".
- Each entry must contain item_id, predicted_label, and confidence.
- predicted_label must be 1 or 0.
- confidence must be a number between 0 and 1, where larger means more likely to be liked.
- Rank the entries from most likely to least likely to be liked.
- Do not mention any explanation outside the JSON.

Output schema:
{{
  "ranked_candidates": [
    {{"item_id": 123, "predicted_label": 1, "confidence": 0.97}},
    {{"item_id": 456, "predicted_label": 0, "confidence": 0.10}}
  ]
}}

There are {candidate_count} candidate movies in total."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_request_record(
    bundle: dict[str, Any],
    user_context: UserContext,
    settings: PromptSettings,
) -> dict[str, Any]:
    messages = build_messages(bundle, user_context, settings)
    return {
        "request_id": f"bundle-{bundle['bundle_id']}",
        "provider": settings.provider,
        "model": settings.model,
        "bundle_id": bundle["bundle_id"],
        "user_id": bundle["user_id"],
        "positive_item_id": bundle["positive_item_id"],
        "positive_movie_title": bundle["positive_movie_title"],
        "bundle_size": bundle["bundle_size"],
        "messages": messages,
        "generation_config": {
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "output_format": settings.output_format,
        },
        "candidates": bundle["items"],
        "evaluation_target": {
            "item_id": bundle["positive_item_id"],
            "movie_title": bundle["positive_movie_title"],
        },
        "provider_notes": {
            "openai_compatible": "messages can be sent directly to any OpenAI-compatible chat API",
            "ollama": "messages can be sent directly to Ollama chat endpoints",
        },
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_manifest(
    path: Path,
    *,
    settings: PromptSettings,
    total_bundles: int,
    total_candidates: int,
    unique_users: int,
) -> None:
    manifest = {
        "provider": settings.provider,
        "model": settings.model,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "max_history_titles": settings.max_history_titles,
        "output_format": settings.output_format,
        "total_bundles": total_bundles,
        "total_candidates": total_candidates,
        "unique_users": unique_users,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def summarize(records: list[dict[str, Any]]) -> None:
    users = {int(row["user_id"]) for row in records}
    candidates = sum(len(row["candidates"]) for row in records)
    print("Phase 3 complete")
    print(f"Prompt requests: {len(records)}")
    print(f"Users covered: {len(users)}")
    print(f"Total candidates embedded in prompts: {candidates}")


def main() -> None:
    args = parse_args()
    settings = PromptSettings(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_history_titles=args.max_history_titles,
        output_format="json",
    )

    contexts = load_phase1_user_contexts(args.phase1_dir)
    profiles = load_phase1_profiles(args.phase1_dir)
    merged_contexts = merge_user_contexts(contexts, profiles)
    bundles = load_phase2_bundles(args.phase2_dir, args.bundle_limit)

    request_records: list[dict[str, Any]] = []
    for bundle in bundles:
        user_id = int(bundle["user_id"])
        user_context = merged_contexts.get(
            user_id,
            UserContext(
                user_id=user_id,
                age=None,
                gender=None,
                occupation=None,
                liked_history_titles=[],
            ),
        )
        request_records.append(build_request_record(bundle, user_context, settings))

    output_dir = args.output_dir
    write_jsonl(output_dir / "prompt_requests.jsonl", request_records)
    write_manifest(
        output_dir / "prompt_manifest.json",
        settings=settings,
        total_bundles=len(request_records),
        total_candidates=sum(len(record["candidates"]) for record in request_records),
        unique_users=len({int(record["user_id"]) for record in request_records}),
    )

    summarize(request_records)


if __name__ == "__main__":
    main()
