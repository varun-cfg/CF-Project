Task: Use an LLM to generate ratings for the Movielens 100K.
Goal: predict ratings for pairs of user-item in the test data.

Constraints:
1. Ratings should be binarized.
2. NDCG and hit rates as metrics.

Plan/Process:

    Phase 1 - Data Engineering and Contextualization:
        Load dataset
        Map IDs to Names
        Binarization
        Chronological split - Earlier ratings as history and recent ones as test data.

    Phase 2 - Evaluation Sampling:
        Positive Sample - Movie actually liked by user
        Negative Samples - Not rated or rated poor by user
        Test Bundle - Positive sample should be rated as high as possible.

    Phase 3 - LLM Prompt
        Context construction
        Prompt Template
        Scripting for batch

    Phase 4 - Inference and Prediction
        Initialize LLM
        Inference Loop - Feed 100 item bundle through prompt.

    Phase 5 - Metric Calculation
        Ranking
        HitRate
        NDCG

    Phase 6 - Report & Demo

---

## Phase 1 Run Guide

### Prerequisites
- Python 3.10+ (tested with Python 3.14)
- MovieLens 100K files in `ml-100k/`

### Command
Run from the project root:

```bash
python phase1.py
```

Optional arguments:
- `--data-dir ml-100k`
- `--output-dir phase1_outputs`
- `--positive-threshold 4`
- `--test-ratio 0.2`
- `--min-test-items 1`

Example with explicit values:

```bash
python phase1.py --data-dir ml-100k --output-dir phase1_outputs --positive-threshold 4 --test-ratio 0.2 --min-test-items 1
```

### Expected Console Output (Current Run)

```text
Phase 1 complete
History rows: 80000
Test rows: 20000
Users in history: 943
Users in test: 943
History positive rate: 0.5725
Test positive rate: 0.4788
```

## Phase 1 Output Files

Generated under `phase1_outputs/`:

1. `history.csv`
    - Chronologically earlier user interactions (per user)
    - Includes mapped movie title, user metadata, original rating, binary label, and split
2. `test.csv`
    - Most recent user interactions (per user)
    - Same schema as `history.csv`
3. `all_enriched.csv`
    - Union of history + test rows
4. `user_context_history_positive.jsonl`
    - Per-user positive (liked) history for LLM context construction in later phases

### CSV Schema

```text
user_id,item_id,movie_title,rating,binary_label,timestamp,age,gender,occupation,zip_code,split
```

### Sample Row from `history.csv`

```text
1,168,Monty Python and the Holy Grail (1974),5,1,874965478,24,M,technician,85711,history
```

### Sample Row from `test.csv`

```text
1,201,Evil Dead II (1987),3,0,878542960,24,M,technician,85711,test
```

### Sample JSONL Record from `user_context_history_positive.jsonl`

```json
{"user_id": 1, "liked_history_count": 131, "liked_history_titles": ["Monty Python and the Holy Grail (1974)", "Empire Strikes Back, The (1980)", "Jean de Florette (1986)"]}
```

## Phase 2 Run Guide

### Purpose
Phase 2 turns the Phase 1 outputs into evaluation bundles for LLM ranking:
- One positive test item the user actually liked
- Negative items sampled from poor-rated and unrated movies
- A fixed bundle size for each user/item test case

### Command
Run from the project root:

```bash
python phase2.py
```

Optional arguments:
- `--phase1-dir phase1_outputs`
- `--data-dir ml-100k`
- `--output-dir phase2_outputs`
- `--bundle-size 100`
- `--max-bundles-per-user 10`
- `--seed 42`

Example with explicit values:

```bash
python phase2.py --phase1-dir phase1_outputs --data-dir ml-100k --output-dir phase2_outputs --bundle-size 100 --max-bundles-per-user 10 --seed 42
```

### Expected Console Output (Current Run)

```text
Phase 2 complete
Bundles: 6153
Users with bundles: 907
Candidates (total rows): 615300
Positive candidates: 6153
Negative candidates (poor rated): 203066
Negative candidates (unrated): 406081
```

## Phase 2 Output Files

Generated under `phase2_outputs/`:

1. `eval_bundles.jsonl`
    - One JSON record per bundle
    - Contains the user, the positive anchor item, bundle size, and the candidate list
2. `eval_candidates.csv`
    - Flat candidate table for easier inspection and downstream ranking

### Candidate CSV Schema

```text
bundle_id,user_id,item_id,movie_title,candidate_type,ground_truth_label,is_target_positive
```

### Sample Row from `eval_candidates.csv`

```text
1,1,497,Bringing Up Baby (1938),unrated,0,0
```

### Sample Bundle Record from `eval_bundles.jsonl`

```json
{"bundle_id": 1, "user_id": 1, "positive_item_id": 209, "positive_movie_title": "This Is Spinal Tap (1984)", "bundle_size": 100, "items": [{"item_id": 497, "movie_title": "Bringing Up Baby (1938)", "candidate_type": "unrated", "ground_truth_label": 0, "is_target_positive": 0}]}
```

## Phase 3 Run Guide

### Purpose
Phase 3 builds provider-neutral LLM prompt payloads from the Phase 2 bundles. The prompt format is intentionally generic so it can be used with:
- OpenAI-compatible APIs
- Other chat APIs with the same message schema
- Ollama-style local chat endpoints later, without rewriting the prompt logic

### Command
Run from the project root:

```bash
python phase3.py
```

Optional arguments:
- `--phase1-dir phase1_outputs`
- `--phase2-dir phase2_outputs`
- `--output-dir phase3_outputs`
- `--provider openai_compatible`
- `--model gpt-4o-mini`
- `--temperature 0.0`
- `--max-tokens 1200`
- `--max-history-titles 30`
- `--bundle-limit 0`

Example with explicit values:

```bash
python phase3.py --phase1-dir phase1_outputs --phase2-dir phase2_outputs --output-dir phase3_outputs --provider openai_compatible --model gpt-4o-mini --temperature 0.0 --max-tokens 1200 --max-history-titles 30
```

### Expected Console Output (Current Run)

```text
Phase 3 complete
Prompt requests: 6153
Users covered: 907
Total candidates embedded in prompts: 615300
```

## Phase 3 Output Files

Generated under `phase3_outputs/`:

1. `prompt_requests.jsonl`
    - One JSON record per bundle
    - Contains the chat `messages`, the candidate list, and evaluation metadata
2. `prompt_manifest.json`
    - Summary of the prompt generation run
    - Records provider, model, decoding settings, and output counts

### Prompt Record Schema

```text
request_id,provider,model,bundle_id,user_id,positive_item_id,positive_movie_title,bundle_size,messages,generation_config,candidates,evaluation_target,provider_notes
```

### Sample Manifest Record

```json
{"provider": "openai_compatible", "model": "gpt-4o-mini", "temperature": 0.0, "max_tokens": 1200, "max_history_titles": 30, "output_format": "json", "total_bundles": 6153, "total_candidates": 615300, "unique_users": 907}
```

### Sample Prompt Shape

```json
{"request_id": "bundle-1", "provider": "openai_compatible", "model": "gpt-4o-mini", "bundle_id": 1, "user_id": 1, "bundle_size": 100, "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]}
```

## Phase 4 Run Guide

### Purpose
Phase 4 sends the Phase 3 prompt payloads to an LLM provider and stores the ranked predictions for each bundle. The runner is provider-agnostic at the prompt layer and supports:
- OpenAI-compatible chat APIs
- Gemini REST API
- Hugging Face Inference API models

### API Keys
Set one of the following before running inference:
- `OPENAI_API_KEY` for `--provider openai`
- `GEMINI_API_KEY` for `--provider gemini`
- `HF_TOKEN` for `--provider huggingface`

You can also pass a key directly with `--api-key`.

### Command
Run from the project root:

```bash
python phase4.py --dry-run --limit 1
```

For a real inference run with OpenAI:

```bash
python phase4.py --provider openai --model gpt-4o-mini --phase3-dir phase3_outputs --phase2-dir phase2_outputs --output-dir phase4_outputs
```

For Gemini:

```bash
python phase4.py --provider gemini --model gemini-1.5-flash --phase3-dir phase3_outputs --phase2-dir phase2_outputs --output-dir phase4_outputs
```

For Hugging Face:

```bash
python phase4.py --provider huggingface --model mistralai/Mistral-7B-Instruct-v0.2 --phase3-dir phase3_outputs --phase2-dir phase2_outputs --output-dir phase4_outputs
```

Optional arguments:
- `--phase3-dir phase3_outputs`
- `--phase2-dir phase2_outputs`
- `--output-dir phase4_outputs`
- `--provider openai`
- `--provider huggingface`
- `--model gpt-4o-mini`
- `--api-key <key>`
- `--api-key-env OPENAI_API_KEY`
- `--base-url <custom endpoint>`
- `--temperature 0.0`
- `--max-output-tokens 1200`
- `--timeout-seconds 120`
- `--retry-count 2`
- `--retry-backoff-seconds 2.0`
- `--limit 0`
- `--dry-run`

### Dry-Run Output (Current Validation)

```text
Phase 4 complete
Mode: dry-run
Bundles processed: 1
Users covered: 1
Scored candidate rows: 0
Rows with errors: 0
```

## Phase 4 Output Files

Generated under `phase4_outputs/`:

1. `bundle_results.jsonl`
    - One record per bundle
    - Stores the original request metadata, raw model text, parsed ranked candidates, and any error message
2. `candidate_predictions.csv`
    - Flat candidate-level predictions for later metric calculation
3. `request_log.jsonl`
    - Lightweight execution log with request id, bundle id, provider, model, and status

### Candidate Prediction Schema

```text
bundle_id,user_id,item_id,movie_title,candidate_type,ground_truth_label,is_target_positive,predicted_label,confidence,predicted_rank,error
```

### Sample Request Log Record

```json
{"request_id": "bundle-1", "bundle_id": 1, "provider": "openai_compatible", "model": "gpt-4o-mini", "status": "dry_run"}
```

### Sample Prediction Row

```text
1,1,497,Bringing Up Baby (1938),unrated,0,0,,,,
```

## Phase 5 Run Guide

### Purpose
Phase 5 calculates ranking metrics from Phase 4 predictions:
- HitRate@K
- NDCG@K

It evaluates each bundle by finding where the true positive test item appears in the predicted ranking.

### Command
Run from the project root:

```bash
python phase5.py
```

Optional arguments:
- `--phase4-dir phase4_outputs`
- `--output-dir phase5_outputs`
- `--ks 1,3,5,10`

Example with explicit values:

```bash
python phase5.py --phase4-dir phase4_outputs --output-dir phase5_outputs --ks 1,3,5,10
```

### Expected Console Output Shape

```text
Phase 5 complete
Bundles evaluated: <count>
Users evaluated: <count>
Average prediction coverage: <value>
HitRate@1: <value>
NDCG@1: <value>
HitRate@3: <value>
NDCG@3: <value>
HitRate@5: <value>
NDCG@5: <value>
HitRate@10: <value>
NDCG@10: <value>
```

## Phase 5 Output Files

Generated under `phase5_outputs/`:

1. `bundle_metrics.csv`
        - One row per bundle
        - Contains positive item rank and prediction coverage for the bundle
2. `metrics_summary.json`
        - Aggregated metrics across all bundles
        - Includes HitRate@K, NDCG@K, bundle count, user count, and average coverage

### Bundle Metrics CSV Schema

```text
bundle_id,user_id,positive_item_id,positive_rank,has_target_positive,prediction_coverage
```

### Sample Summary JSON

```json
{
    "phase": 5,
    "metrics": {
        "bundle_count": 6153,
        "user_count": 907,
        "avg_prediction_coverage": 1.0,
        "hit_rate@1": 0.18,
        "ndcg@1": 0.18,
        "hit_rate@3": 0.34,
        "ndcg@3": 0.27,
        "hit_rate@5": 0.44,
        "ndcg@5": 0.31,
        "hit_rate@10": 0.56,
        "ndcg@10": 0.35
    },
    "ks": [1, 3, 5, 10]
}
```

## Pipeline Bootstrap

Use `pipeline.ps1` when you want to run the full workflow sequentially from one place.

### What It Does
- Runs Phase 1 through Phase 5 in order
- Sets the API keys in the environment for the current run
- Supports `openai`, `gemini`, and `huggingface` providers for Phase 4
- Supports `-DryRun` so you can validate the full pipeline without calling an external API

### Command

```powershell
powershell -ExecutionPolicy Bypass -File pipeline.ps1 -Provider openai -Model gpt-4o-mini
```

Dry-run validation:

```powershell
powershell -ExecutionPolicy Bypass -File pipeline.ps1 -DryRun -Limit 1
```

### Common Parameters
- `-Provider openai`, `-Provider gemini`, or `-Provider huggingface`
- `-Model gpt-4o-mini` or a Gemini model name such as `gemini-1.5-flash`
- `-OpenAiApiKey <key>` for OpenAI runs
- `-GeminiApiKey <key>` for Gemini runs
- `-HuggingFaceApiKey <token>` for Hugging Face runs
- `-HuggingFaceBaseUrl <url>` for custom Hugging Face inference endpoints
- `-Phase1DataDir ml-100k`
- `-Phase1OutputDir phase1_outputs`
- `-Phase2OutputDir phase2_outputs`
- `-Phase3OutputDir phase3_outputs`
- `-Phase4OutputDir phase4_outputs`
- `-Phase5OutputDir phase5_outputs`
- `-BundleSize 100`
- `-MaxBundlesPerUser 10`
- `-Temperature 0.0`
- `-MaxTokens 1200`
- `-Limit 1` to keep validation small
- `-DryRun` to skip external inference calls

### Pipeline Output
The script prints the status of each phase and writes outputs to the existing phase folders:
- `phase1_outputs/`
- `phase2_outputs/`
- `phase3_outputs/`
- `phase4_outputs/`
- `phase5_outputs/`