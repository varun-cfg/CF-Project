from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from math import log2
from pathlib import Path


@dataclass(frozen=True)
class CandidatePrediction:
    bundle_id: int
    user_id: int
    item_id: int
    ground_truth_label: int
    is_target_positive: int
    predicted_label: int | None
    confidence: float | None
    predicted_rank: int | None


@dataclass(frozen=True)
class BundleMetrics:
    bundle_id: int
    user_id: int
    positive_item_id: int | None
    positive_rank: int | None
    has_target_positive: int
    prediction_coverage: float



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 5: Compute ranking metrics (HitRate and NDCG) from Phase 4 candidate predictions."
    )
    parser.add_argument(
        "--phase4-dir",
        type=Path,
        default=Path("phase4_outputs"),
        help="Directory containing candidate_predictions.csv from Phase 4.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase5_outputs"),
        help="Directory where Phase 5 metrics artifacts will be written.",
    )
    parser.add_argument(
        "--ks",
        type=str,
        default="1,3,5,10",
        help="Comma-separated cutoffs for HitRate@K and NDCG@K.",
    )
    return parser.parse_args()



def parse_ks(raw_ks: str) -> list[int]:
    ks: list[int] = []
    for token in raw_ks.split(","):
        token = token.strip()
        if not token:
            continue
        value = int(token)
        if value < 1:
            raise ValueError("All K values must be >= 1.")
        ks.append(value)
    if not ks:
        raise ValueError("At least one K value is required in --ks.")
    return sorted(set(ks))



def parse_optional_int(value: str) -> int | None:
    value = value.strip()
    if not value:
        return None
    return int(value)



def parse_optional_float(value: str) -> float | None:
    value = value.strip()
    if not value:
        return None
    return float(value)



def load_candidate_predictions(path: Path) -> list[CandidatePrediction]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    rows: list[CandidatePrediction] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "bundle_id",
            "user_id",
            "item_id",
            "ground_truth_label",
            "is_target_positive",
            "predicted_label",
            "confidence",
            "predicted_rank",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise ValueError(f"candidate_predictions.csv missing required columns: {missing_str}")

        for row in reader:
            rows.append(
                CandidatePrediction(
                    bundle_id=int(row["bundle_id"]),
                    user_id=int(row["user_id"]),
                    item_id=int(row["item_id"]),
                    ground_truth_label=int(row["ground_truth_label"]),
                    is_target_positive=int(row["is_target_positive"]),
                    predicted_label=parse_optional_int(row["predicted_label"]),
                    confidence=parse_optional_float(row["confidence"]),
                    predicted_rank=parse_optional_int(row["predicted_rank"]),
                )
            )
    return rows



def rank_candidates(candidates: list[CandidatePrediction]) -> list[CandidatePrediction]:
    # Prefer explicit model rank first, then confidence; keep unscored items at the end.
    return sorted(
        candidates,
        key=lambda row: (
            row.predicted_rank is None,
            row.predicted_rank if row.predicted_rank is not None else 10**9,
            -(row.confidence if row.confidence is not None else -1.0),
            row.item_id,
        ),
    )



def compute_bundle_metrics(bundle_rows: list[CandidatePrediction]) -> BundleMetrics:
    ranked = rank_candidates(bundle_rows)
    positive_item_id = None
    positive_rank = None

    for index, row in enumerate(ranked, start=1):
        if row.is_target_positive == 1:
            positive_item_id = row.item_id
            positive_rank = index
            break

    scored_count = sum(1 for row in bundle_rows if row.predicted_label is not None)
    coverage = scored_count / len(bundle_rows) if bundle_rows else 0.0

    return BundleMetrics(
        bundle_id=bundle_rows[0].bundle_id,
        user_id=bundle_rows[0].user_id,
        positive_item_id=positive_item_id,
        positive_rank=positive_rank,
        has_target_positive=1 if positive_item_id is not None else 0,
        prediction_coverage=coverage,
    )



def hit_at_k(positive_rank: int | None, k: int) -> float:
    if positive_rank is None:
        return 0.0
    return 1.0 if positive_rank <= k else 0.0



def ndcg_at_k(positive_rank: int | None, k: int) -> float:
    if positive_rank is None or positive_rank > k:
        return 0.0
    return 1.0 / log2(positive_rank + 1.0)



def aggregate_metrics(bundle_metrics: list[BundleMetrics], ks: list[int]) -> dict[str, float | int]:
    result: dict[str, float | int] = {
        "bundle_count": len(bundle_metrics),
        "user_count": len({row.user_id for row in bundle_metrics}),
        "avg_prediction_coverage": 0.0,
    }

    if not bundle_metrics:
        for k in ks:
            result[f"hit_rate@{k}"] = 0.0
            result[f"ndcg@{k}"] = 0.0
        return result

    result["avg_prediction_coverage"] = sum(row.prediction_coverage for row in bundle_metrics) / len(bundle_metrics)

    for k in ks:
        hit_sum = sum(hit_at_k(row.positive_rank, k) for row in bundle_metrics)
        ndcg_sum = sum(ndcg_at_k(row.positive_rank, k) for row in bundle_metrics)
        result[f"hit_rate@{k}"] = hit_sum / len(bundle_metrics)
        result[f"ndcg@{k}"] = ndcg_sum / len(bundle_metrics)

    return result



def write_bundle_metrics_csv(path: Path, rows: list[BundleMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bundle_id",
                "user_id",
                "positive_item_id",
                "positive_rank",
                "has_target_positive",
                "prediction_coverage",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "bundle_id": row.bundle_id,
                    "user_id": row.user_id,
                    "positive_item_id": row.positive_item_id if row.positive_item_id is not None else "",
                    "positive_rank": row.positive_rank if row.positive_rank is not None else "",
                    "has_target_positive": row.has_target_positive,
                    "prediction_coverage": f"{row.prediction_coverage:.6f}",
                }
            )



def write_summary_json(path: Path, summary: dict[str, float | int], ks: list[int]) -> None:
    payload = {
        "phase": 5,
        "metrics": summary,
        "ks": ks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True, indent=2)



def summarize(summary: dict[str, float | int], ks: list[int]) -> None:
    print("Phase 5 complete")
    print(f"Bundles evaluated: {summary['bundle_count']}")
    print(f"Users evaluated: {summary['user_count']}")
    print(f"Average prediction coverage: {float(summary['avg_prediction_coverage']):.4f}")
    for k in ks:
        print(f"HitRate@{k}: {float(summary[f'hit_rate@{k}']):.4f}")
        print(f"NDCG@{k}: {float(summary[f'ndcg@{k}']):.4f}")



def main() -> None:
    args = parse_args()
    ks = parse_ks(args.ks)

    predictions_path = args.phase4_dir / "candidate_predictions.csv"
    predictions = load_candidate_predictions(predictions_path)

    grouped: dict[int, list[CandidatePrediction]] = defaultdict(list)
    for row in predictions:
        grouped[row.bundle_id].append(row)

    bundle_metrics = [compute_bundle_metrics(rows) for rows in grouped.values()]
    bundle_metrics.sort(key=lambda row: row.bundle_id)

    summary = aggregate_metrics(bundle_metrics, ks)

    output_dir = args.output_dir
    write_bundle_metrics_csv(output_dir / "bundle_metrics.csv", bundle_metrics)
    write_summary_json(output_dir / "metrics_summary.json", summary, ks)

    summarize(summary, ks)


if __name__ == "__main__":
    main()
