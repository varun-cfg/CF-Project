from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Build evaluation bundles with one positive and multiple negatives."
    )
    parser.add_argument(
        "--phase1-dir",
        type=Path,
        default=Path("phase1_outputs"),
        help="Directory containing phase1 outputs (history.csv and test.csv).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ml-100k"),
        help="Directory containing raw MovieLens files (for full movie catalog).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase2_outputs"),
        help="Directory where phase2 files will be written.",
    )
    parser.add_argument(
        "--bundle-size",
        type=int,
        default=100,
        help="Number of candidate items per bundle (1 positive + bundle_size-1 negatives).",
    )
    parser.add_argument(
        "--max-bundles-per-user",
        type=int,
        default=10,
        help="Maximum number of positive test anchors per user.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling/shuffling.",
    )
    return parser.parse_args()


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_item_titles(data_dir: Path) -> dict[int, str]:
    items_path = data_dir / "u.item"
    titles: dict[int, str] = {}
    with items_path.open("r", encoding="latin-1", newline="") as f:
        reader = csv.reader(f, delimiter="|")
        for parts in reader:
            if not parts:
                continue
            item_id = int(parts[0])
            titles[item_id] = parts[1]
    return titles


def sample_k(rng: random.Random, pool: list[int], k: int) -> list[int]:
    if k <= 0:
        return []
    if k >= len(pool):
        return pool.copy()
    return rng.sample(pool, k)


def build_phase2_bundles(
    history_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    item_titles: dict[int, str],
    bundle_size: int,
    max_bundles_per_user: int,
    rng: random.Random,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if bundle_size < 2:
        raise ValueError("--bundle-size must be >= 2.")
    if max_bundles_per_user < 1:
        raise ValueError("--max-bundles-per-user must be >= 1.")

    all_item_ids = set(item_titles.keys())

    interacted_by_user: dict[int, set[int]] = defaultdict(set)
    poor_by_user: dict[int, set[int]] = defaultdict(set)
    positives_test_by_user: dict[int, list[dict[str, str]]] = defaultdict(list)

    for row in history_rows + test_rows:
        user_id = int(row["user_id"])
        item_id = int(row["item_id"])
        binary_label = int(row["binary_label"])
        interacted_by_user[user_id].add(item_id)
        if binary_label == 0:
            poor_by_user[user_id].add(item_id)

    for row in test_rows:
        if int(row["binary_label"]) == 1:
            positives_test_by_user[int(row["user_id"])].append(row)

    bundles: list[dict[str, object]] = []
    flat_candidates: list[dict[str, object]] = []
    bundle_id = 0

    for user_id in sorted(positives_test_by_user):
        positive_rows = positives_test_by_user[user_id]
        rng.shuffle(positive_rows)
        selected_positives = positive_rows[:max_bundles_per_user]

        interacted = interacted_by_user[user_id]
        poor_candidates_all = list(poor_by_user[user_id])
        unrated_candidates_all = list(all_item_ids - interacted)

        for pos_row in selected_positives:
            pos_item_id = int(pos_row["item_id"])

            poor_candidates = [i for i in poor_candidates_all if i != pos_item_id]
            unrated_candidates = [i for i in unrated_candidates_all if i != pos_item_id]

            neg_needed = bundle_size - 1
            neg_from_poor = min(len(poor_candidates), neg_needed // 2)
            neg_from_unrated = neg_needed - neg_from_poor

            sampled_poor = sample_k(rng, poor_candidates, neg_from_poor)
            sampled_unrated = sample_k(rng, unrated_candidates, neg_from_unrated)

            # Backfill from whichever source still has capacity.
            if len(sampled_poor) + len(sampled_unrated) < neg_needed:
                missing = neg_needed - (len(sampled_poor) + len(sampled_unrated))
                used = set(sampled_poor) | set(sampled_unrated)
                remainder = [
                    i
                    for i in (poor_candidates + unrated_candidates)
                    if i not in used
                ]
                sampled_extra = sample_k(rng, remainder, missing)
                for item_id in sampled_extra:
                    if item_id in poor_by_user[user_id]:
                        sampled_poor.append(item_id)
                    else:
                        sampled_unrated.append(item_id)

            negatives: list[dict[str, object]] = []
            for item_id in sampled_poor:
                negatives.append(
                    {
                        "item_id": item_id,
                        "movie_title": item_titles.get(item_id, f"UNKNOWN_ITEM_{item_id}"),
                        "candidate_type": "poor_rated",
                        "ground_truth_label": 0,
                        "is_target_positive": 0,
                    }
                )
            for item_id in sampled_unrated:
                negatives.append(
                    {
                        "item_id": item_id,
                        "movie_title": item_titles.get(item_id, f"UNKNOWN_ITEM_{item_id}"),
                        "candidate_type": "unrated",
                        "ground_truth_label": 0,
                        "is_target_positive": 0,
                    }
                )

            # Skip this positive anchor if we cannot create a full bundle.
            if len(negatives) != neg_needed:
                continue

            positive = {
                "item_id": pos_item_id,
                "movie_title": pos_row["movie_title"],
                "candidate_type": "positive_test",
                "ground_truth_label": 1,
                "is_target_positive": 1,
            }

            items = [positive] + negatives
            rng.shuffle(items)

            bundle_id += 1
            record = {
                "bundle_id": bundle_id,
                "user_id": user_id,
                "positive_item_id": pos_item_id,
                "positive_movie_title": pos_row["movie_title"],
                "bundle_size": bundle_size,
                "items": items,
            }
            bundles.append(record)

            for candidate in items:
                flat_candidates.append(
                    {
                        "bundle_id": bundle_id,
                        "user_id": user_id,
                        "item_id": candidate["item_id"],
                        "movie_title": candidate["movie_title"],
                        "candidate_type": candidate["candidate_type"],
                        "ground_truth_label": candidate["ground_truth_label"],
                        "is_target_positive": candidate["is_target_positive"],
                    }
                )

    return bundles, flat_candidates


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(bundles: list[dict[str, object]], flat_rows: list[dict[str, object]]) -> None:
    users = {int(row["user_id"]) for row in bundles}
    positives = sum(1 for row in flat_rows if int(row["is_target_positive"]) == 1)
    poor_negatives = sum(1 for row in flat_rows if row["candidate_type"] == "poor_rated")
    unrated_negatives = sum(1 for row in flat_rows if row["candidate_type"] == "unrated")

    print("Phase 2 complete")
    print(f"Bundles: {len(bundles)}")
    print(f"Users with bundles: {len(users)}")
    print(f"Candidates (total rows): {len(flat_rows)}")
    print(f"Positive candidates: {positives}")
    print(f"Negative candidates (poor rated): {poor_negatives}")
    print(f"Negative candidates (unrated): {unrated_negatives}")


def main() -> None:
    args = parse_args()
    history_path = args.phase1_dir / "history.csv"
    test_path = args.phase1_dir / "test.csv"

    if not history_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Missing phase1 outputs. Expected history.csv and test.csv in --phase1-dir."
        )

    history_rows = load_csv_rows(history_path)
    test_rows = load_csv_rows(test_path)
    item_titles = load_item_titles(args.data_dir)

    rng = random.Random(args.seed)
    bundles, flat_rows = build_phase2_bundles(
        history_rows=history_rows,
        test_rows=test_rows,
        item_titles=item_titles,
        bundle_size=args.bundle_size,
        max_bundles_per_user=args.max_bundles_per_user,
        rng=rng,
    )

    write_jsonl(args.output_dir / "eval_bundles.jsonl", bundles)
    write_csv(
        args.output_dir / "eval_candidates.csv",
        flat_rows,
        fieldnames=[
            "bundle_id",
            "user_id",
            "item_id",
            "movie_title",
            "candidate_type",
            "ground_truth_label",
            "is_target_positive",
        ],
    )

    summarize(bundles, flat_rows)


if __name__ == "__main__":
    main()
