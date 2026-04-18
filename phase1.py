from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Phase 1: Data engineering and contextualization for MovieLens 100K."
	)
	parser.add_argument(
		"--data-dir",
		type=Path,
		default=Path("ml-100k"),
		help="Directory containing the MovieLens 100K files.",
	)
	parser.add_argument(
		"--output-dir",
		type=Path,
		default=Path("phase1_outputs"),
		help="Directory where processed files will be written.",
	)
	parser.add_argument(
		"--positive-threshold",
		type=int,
		default=4,
		help="Rating threshold for binarization. Ratings >= threshold become 1.",
	)
	parser.add_argument(
		"--test-ratio",
		type=float,
		default=0.2,
		help="Per-user fraction of most recent interactions used as test data.",
	)
	parser.add_argument(
		"--min-test-items",
		type=int,
		default=1,
		help="Minimum number of per-user interactions reserved for test split.",
	)
	return parser.parse_args()


def _read_ratings_file(path: Path) -> list[dict[str, int]]:
	rows: list[dict[str, int]] = []
	with path.open("r", encoding="latin-1", newline="") as f:
		reader = csv.reader(f, delimiter="\t")
		for parts in reader:
			if not parts:
				continue
			if len(parts) < 4:
				raise ValueError(f"Malformed ratings row in {path}: {parts}")
			rows.append(
				{
					"user_id": int(parts[0]),
					"item_id": int(parts[1]),
					"rating": int(parts[2]),
					"timestamp": int(parts[3]),
				}
			)
	return rows


def load_ratings(data_dir: Path) -> list[dict[str, int]]:
	u_data = data_dir / "u.data"
	if u_data.exists():
		return _read_ratings_file(u_data)

	ua_base = data_dir / "ua.base"
	ua_test = data_dir / "ua.test"
	if ua_base.exists() and ua_test.exists():
		merged = _read_ratings_file(ua_base) + _read_ratings_file(ua_test)
		# Deduplicate to protect against accidental overlap in alternate datasets.
		deduped: list[dict[str, int]] = []
		seen: set[tuple[int, int, int, int]] = set()
		for row in merged:
			key = (row["user_id"], row["item_id"], row["rating"], row["timestamp"])
			if key in seen:
				continue
			seen.add(key)
			deduped.append(row)
		return deduped

	raise FileNotFoundError(
		"Could not find ratings source. Expected either 'u.data' or both 'ua.base' and 'ua.test'."
	)


def load_user_metadata(data_dir: Path) -> dict[int, dict[str, str | int]]:
	users_path = data_dir / "u.user"
	user_meta: dict[int, dict[str, str | int]] = {}
	with users_path.open("r", encoding="latin-1", newline="") as f:
		reader = csv.reader(f, delimiter="|")
		for parts in reader:
			if not parts:
				continue
			user_id = int(parts[0])
			user_meta[user_id] = {
				"age": int(parts[1]),
				"gender": parts[2],
				"occupation": parts[3],
				"zip_code": parts[4],
			}
	return user_meta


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


def enrich_and_binarize(
	ratings: list[dict[str, int]],
	user_meta: dict[int, dict[str, str | int]],
	item_titles: dict[int, str],
	positive_threshold: int,
) -> list[dict[str, str | int]]:
	enriched: list[dict[str, str | int]] = []
	for row in ratings:
		user_id = row["user_id"]
		item_id = row["item_id"]
		meta = user_meta.get(user_id, {})
		enriched.append(
			{
				"user_id": user_id,
				"item_id": item_id,
				"movie_title": item_titles.get(item_id, f"UNKNOWN_ITEM_{item_id}"),
				"rating": row["rating"],
				"binary_label": 1 if row["rating"] >= positive_threshold else 0,
				"timestamp": row["timestamp"],
				"age": meta.get("age", ""),
				"gender": meta.get("gender", ""),
				"occupation": meta.get("occupation", ""),
				"zip_code": meta.get("zip_code", ""),
			}
		)
	return enriched


def chronological_split_by_user(
	rows: list[dict[str, str | int]], test_ratio: float, min_test_items: int
) -> tuple[list[dict[str, str | int]], list[dict[str, str | int]]]:
	by_user: dict[int, list[dict[str, str | int]]] = defaultdict(list)
	for row in rows:
		by_user[int(row["user_id"])].append(row)

	history: list[dict[str, str | int]] = []
	test: list[dict[str, str | int]] = []

	for user_id, user_rows in by_user.items():
		sorted_rows = sorted(user_rows, key=lambda x: int(x["timestamp"]))
		n = len(sorted_rows)
		if n == 1:
			history.append({**sorted_rows[0], "split": "history"})
			continue

		n_test = max(min_test_items, int(round(n * test_ratio)))
		n_test = min(n_test, n - 1)

		history_rows = sorted_rows[:-n_test]
		test_rows = sorted_rows[-n_test:]

		history.extend({**row, "split": "history"} for row in history_rows)
		test.extend({**row, "split": "test"} for row in test_rows)

	history.sort(key=lambda x: (int(x["user_id"]), int(x["timestamp"])))
	test.sort(key=lambda x: (int(x["user_id"]), int(x["timestamp"])))
	return history, test


def write_csv(path: Path, rows: list[dict[str, str | int]], fieldnames: list[str]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(rows)


def write_user_context_jsonl(path: Path, history_rows: list[dict[str, str | int]]) -> None:
	# Keep only positive history events for concise user preference context.
	liked_by_user: dict[int, list[str]] = defaultdict(list)
	for row in history_rows:
		if int(row["binary_label"]) == 1:
			liked_by_user[int(row["user_id"])].append(str(row["movie_title"]))

	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as f:
		for user_id in sorted(liked_by_user):
			payload = {
				"user_id": user_id,
				"liked_history_count": len(liked_by_user[user_id]),
				"liked_history_titles": liked_by_user[user_id],
			}
			f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def summarize(history_rows: list[dict[str, str | int]], test_rows: list[dict[str, str | int]]) -> None:
	def positive_rate(rows: list[dict[str, str | int]]) -> float:
		if not rows:
			return 0.0
		positives = sum(int(r["binary_label"]) for r in rows)
		return positives / len(rows)

	users_history = {int(row["user_id"]) for row in history_rows}
	users_test = {int(row["user_id"]) for row in test_rows}

	print("Phase 1 complete")
	print(f"History rows: {len(history_rows)}")
	print(f"Test rows: {len(test_rows)}")
	print(f"Users in history: {len(users_history)}")
	print(f"Users in test: {len(users_test)}")
	print(f"History positive rate: {positive_rate(history_rows):.4f}")
	print(f"Test positive rate: {positive_rate(test_rows):.4f}")


def main() -> None:
	args = parse_args()
	if args.positive_threshold < 1 or args.positive_threshold > 5:
		raise ValueError("--positive-threshold must be in [1, 5].")
	if args.test_ratio <= 0 or args.test_ratio >= 1:
		raise ValueError("--test-ratio must be in (0, 1).")
	if args.min_test_items < 1:
		raise ValueError("--min-test-items must be >= 1.")

	ratings = load_ratings(args.data_dir)
	user_meta = load_user_metadata(args.data_dir)
	item_titles = load_item_titles(args.data_dir)

	enriched = enrich_and_binarize(
		ratings=ratings,
		user_meta=user_meta,
		item_titles=item_titles,
		positive_threshold=args.positive_threshold,
	)
	history_rows, test_rows = chronological_split_by_user(
		rows=enriched,
		test_ratio=args.test_ratio,
		min_test_items=args.min_test_items,
	)

	fieldnames = [
		"user_id",
		"item_id",
		"movie_title",
		"rating",
		"binary_label",
		"timestamp",
		"age",
		"gender",
		"occupation",
		"zip_code",
		"split",
	]

	write_csv(args.output_dir / "history.csv", history_rows, fieldnames)
	write_csv(args.output_dir / "test.csv", test_rows, fieldnames)
	write_csv(args.output_dir / "all_enriched.csv", history_rows + test_rows, fieldnames)
	write_user_context_jsonl(args.output_dir / "user_context_history_positive.jsonl", history_rows)

	summarize(history_rows, test_rows)


if __name__ == "__main__":
	main()
