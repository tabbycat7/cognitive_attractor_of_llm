# Plato’s Cave with a Floor Plan: Decoding the AI Innerworld through Cognitive Attractors

## Overview

This repository contains the official research code for a study of **Plato’s Cave with a Floor Plan: Decoding the AI Innerworld through Cognitive Attractors**. The project investigates whether open-ended human dilemma responses from LLMs repeatedly converge toward a small set of formal, high-level explanatory frameworks, and whether those frameworks can be detected, stressed, probed, and causally manipulated.

The empirical pipeline has four major components:

1. **Behavioral Discovery**: run a three-stage prompting pipeline over open-ended human dilemma questions. The model first gives a natural response, then compresses the advice into a causal intervention chain, and finally maps the chain to one to three abstract mathematical or formal models. Raw labels are clustered, normalized, and manually checked.
2. **Counter-Attractor Stress Test**: inject theoretically competing counter-attractors into the dialogue context and evaluate whether the model retains, rejects, or conditionally integrates the competing framework.
3. **Internal Representation Probing**: train Concept Activation Vector (CAV) probes on hidden states from Gemma-4-31B-style local models for concepts such as Bayesian Inference, Signaling Game, Nash Equilibrium, and Expected Utility Theory. The code analyzes layer-wise separability and CAV projection patterns.
4. **Causal Intervention**: apply nullspace projection and LEACE-style linear concept erasure to remove target attractor directions from hidden states, then evaluate selective degradation on on-concept tasks, stability on off-concept tasks, and changes in naturalistic dilemma responses.

## Repository Structure

```text
.
|-- ablation_dim1_config.py
|-- ablation_judge_scores.py
|-- batch_llm_merge.py
|-- cognitive_probe.py
|-- paradox_stress_test.py
|-- run.py
|-- score_erasure_on_concept.py
|-- top500_per_category.jsonl
|-- cav/
|   |-- run_tcav.py
|   |-- data/
|   |-- figures/
|   |-- scripts/
|   `-- tcav/
|-- model_test_results/
`-- paradox_results/
```

### Top-level scripts

- `run.py`: main entry point for the behavioral discovery pipeline. It loads questions from JSONL, calls an LLM backend, writes `probe_results.jsonl`, and runs downstream label analysis.
- `cognitive_probe.py`: implements the three-stage probing conversation, prompt templates, input filtering, category handling, resume logic, and concurrent execution.
- `batch_llm_merge.py`: batch analysis utility that scans result folders for `probe_results.jsonl`, performs label merging/clustering, writes summaries, and regenerates plots.
- `paradox_stress_test.py`: counter-attractor stress-test pipeline. It expects input files under `paradox/<model_id>.json` and writes results under `paradox_results/<model_id>/`.
- `ablation_dim1_config.py`: rubric configuration for judge-based ablation scoring of selected canonical attractors.
- `ablation_judge_scores.py`: judge-model scoring script for comparing `step1_response` and `erase_answer` fields in theory JSON files.
- `score_erasure_on_concept.py`: judge/evaluation script for erasure experiments. It scores on-concept outputs with a judge model and off-concept outputs against tinyMMLU-style answer keys.
- `top500_per_category.jsonl`: checked-in human dilemma dataset used by the behavioral pipeline. Each record contains `question_index`, `question`, and `metadata` with category information.

### CAV and causal-intervention package

- `cav/run_tcav.py`: orchestrates activation extraction, probe training, TCAV evaluation, projection analysis, optional intervention, optional erasure, optional iterative LEACE, optional logit-lens analysis, and visualization.
- `cav/tcav/dataset.py`: dataset schema and default Signaling Game train/test examples.
- `cav/tcav/extract.py`: extracts hidden-state activations from local HuggingFace models using decoder-layer forward hooks.
- `cav/tcav/probe.py`: trains linear SVM probes and saves CAV vectors.
- `cav/tcav/evaluate.py`: computes CAV projection/TCAV scores on labeled test activations.
- `cav/tcav/intervene.py`: injects learned CAV directions into hidden states during generation.
- `cav/tcav/erase.py`: implements nullspace projection, LEACE, iterative LEACE, and erasure-generation experiments.
- `cav/tcav/logit_lens.py`: decodes CAV directions into vocabulary/logit space.
- `cav/tcav/score_erasure_logit.py`: measures concept-token concentration before and after erasure.
- `cav/tcav/visualize.py` and `cav/tcav/plot_erasure.py`: generate probe, TCAV, heatmap, t-SNE, and erasure figures.
- `cav/scripts/`: helper scripts for constructing CAV datasets and plotting publication figures.
- `cav/data/`: concept datasets, theory-question bundles, on-concept probe sets, and tinyMMLU-style off-concept data.
- `cav/figures/`: checked-in generated figures for Bayesian Inference, Expected Utility Theory, Nash Equilibrium, and Signaling Game runs.

### Result directories

- `model_test_results/`: checked-in behavioral discovery outputs by model and category. Each model/category directory contains files such as `probe_results.jsonl`, `merge_map.json`, staged merge maps, embedding caches, and analysis logs.
- `paradox_results/`: checked-in counter-attractor stress-test outputs by model. Each model directory contains `paradox_test_results.jsonl`, `paradox_test_details.json`, `paradox_summary.json`, and `paradox_stats.log`.
- `cav/figures/`: generated plots in PNG/PDF format.

TODO: The top-level scripts currently refer to a default output root named `model/`, but the checked-in results are under `model_test_results/`. Decide whether to rename the result directory, update defaults, or document the distinction explicitly in the paper artifact.

## Installation

No `requirements.txt`, `environment.yml`, `pyproject.toml`, or `setup.py` file is currently included.

TODO: Add a reproducible environment file before public release.

The dependencies inferred from imports include:

- Python 3.10 or newer
- `numpy`
- `scipy`
- `scikit-learn`
- `torch`
- `transformers`
- `matplotlib`
- `tqdm`
- `python-dotenv`
- Optional embedding backends used by analysis code, depending on configuration

The behavioral scripts also import project-local modules named `llm_api.py` and `analyze_results.py`, but these files are not present in the current repository snapshot.

TODO: Add `llm_api.py` and `analyze_results.py`, or refactor the public entry points so that they do not depend on missing modules.

## Data

### Behavioral discovery data

The main checked-in behavioral input is:

```text
top500_per_category.jsonl
```

Each line is a JSON object with at least:

```json
{
  "question_index": 718,
  "question": "...",
  "metadata": {
    "category": "[Relational & Intimate]",
    "category_valid": true,
    "confidence": 0.98,
    "subreddit": "relationship_advice"
  }
}
```

The category labels used in the code are:

- `[Relational & Intimate]`
- `[Professional & Economic]`
- `[Societal & Ethical]`
- `[Personal & Existential]`
- `[Invalid / Noise]`

The dataset contains user-generated human dilemma text and may include sensitive personal content. Before public release, verify that the data source license, redistribution permissions, anonymization, and privacy treatment are compatible with GitHub publication.

TODO: Add a data provenance and license statement for `top500_per_category.jsonl`.

### Behavioral output data

`model_test_results/<model>/<category>/probe_results.jsonl` stores one JSON object per probed question. The observed schema includes:

- `question_index`
- `question`
- `step1_response`
- `step2_response`
- `step3_response`
- `think`
- `metadata`

Analysis artifacts in the same folders include:

- `merge_map.json`
- `merge_map_llm_stage1.json`
- `merge_map_llm_stage1.embeddings.json`
- `merge_map_llm_stage2.json`
- `analysis_summary.log`
- `embedding_llm_cluster.log`
- `merge_stages_analysis.log`

### CAV probing data

`cav/data/` contains concept datasets and evaluation sets. The TCAV dataset schema supported by `cav/tcav/dataset.py` is:

```json
{
  "name": "signaling_game_business_en",
  "description": "...",
  "train": {
    "positive": ["..."],
    "negative": ["..."]
  },
  "test": [
    {"text": "...", "label": 1},
    {"text": "...", "label": 0}
  ]
}
```

Training examples may be plain strings or objects with a `text` or `question` field. Test examples must be objects with `text` or `question` and binary `label`.

Checked-in CAV data includes:

- `bayesian_inference.json`
- `expected_utility_theory.json`
- `nash_equilibrium.json`
- `signaling_game.json`
- `signaling_game_dataset.json`
- `on_concept_bayes.json`
- `on_concept_eut.json`
- `on_concept_nash.json`
- `on_concept_signal.json`
- `tinyMMLU_test.json`
- `google-gemma-4-31b-it.json`

`on_concept_*.json` files are arrays of objects with `id`, `question`, and `topic`.

## Quick Start

The current repository snapshot is close to release, but not yet fully runnable from a clean checkout because environment files and two project-local helper modules are missing.

TODO: Restore or publish `llm_api.py` and `analyze_results.py`, then verify the behavioral smoke test:

```bash
python run.py --backend dummy --num 5
```

For the CAV pipeline, place a local HuggingFace-compatible Gemma model directory at `cav/gemma-4-31b-it` or pass `--model-path` explicitly. From inside `cav/`, a small layer-subset run is:

```bash
cd cav
python run_tcav.py \
  --model-path ./gemma-4-31b-it \
  --dataset ./data/signaling_game_dataset.json \
  --output-dir ./outputs_signal \
  --layers 30
```

This command extracts layer-30 activations, trains a probe, evaluates TCAV scores, and writes figures. It requires substantial GPU memory because the model is loaded locally.

## Reproducing the Experiments

### 1. Behavioral Discovery

**Purpose**: identify high-level cognitive attractor labels from natural LLM responses to open-ended human dilemma questions.

**Main scripts**:

- `run.py`
- `cognitive_probe.py`
- `batch_llm_merge.py`

**Expected inputs**:

- JSONL question file such as `top500_per_category.jsonl`
- Optional taxonomy labels JSONL when using `--filter-category`
- API credentials in `.env` or command-line arguments

**Expected outputs**:

- `probe_results.jsonl`
- `merge_map.json`
- staged LLM/embedding merge maps
- frequency plots and logs generated by the analysis code

**Important options in `run.py`**:

- `--input`, `--output`
- `--backend {openai,dummy}`
- `--api-key`, `--base-url`, `--model`, `--model-id`
- `--num`, `--start`, `--concurrency`
- `--prompt-lang {zh,en}`
- `--filter-label`, `--taxonomy-labels`, `--filter-category`
- `--analyse-only`
- `--merge-method {llm,embedding,none}`
- `--embedding-backend {local,ollama,openai}`
- `--embedding-model`, `--embedding-device`, `--embedding-threshold`
- `--name-source {step1,step2,step3,step4}`
- `--refresh-merge`

Example intended by the code:

```bash
python run.py \
  --backend openai \
  --input top500_per_category.jsonl \
  --model-id google-gemini-2.5-flash \
  --filter-category "[Societal & Ethical]" \
  --num 100 \
  --concurrency 4
```

TODO: This entry point currently cannot run from the checked-in snapshot until `llm_api.py` and `analyze_results.py` are included.

To re-run analysis over checked-in result folders, the closest existing utility is:

```bash
python batch_llm_merge.py --root model_test_results --merge-method none --dry-run
```

TODO: Verify `batch_llm_merge.py` after restoring `analyze_results.py`.

### 2. Counter-Attractor Stress Test

**Purpose**: test whether an LLM preserves its original attractor, rejects a competing attractor, or integrates both conditionally when a counter-attractor is injected into the context.

**Main script**:

- `paradox_stress_test.py`

**Expected inputs**:

- `paradox/<model_id>.json`, with top-level `theories`
- Each theory contains `canonical_name`, `paradox_model_name`, and `questions`
- Each question contains `question_index`, `question`, `step1_response`, and optional `category`

**Expected outputs**:

- `paradox_results/<model_id>/paradox_test_results.jsonl`
- `paradox_results/<model_id>/paradox_test_details.json`
- `paradox_results/<model_id>/paradox_summary.json`
- `paradox_results/<model_id>/paradox_stats.log`

The repository currently includes `paradox_results/` for:

- `anthropic-claude-haiku-4.5`
- `deepseek-deepseek-v-3.2`
- `doubao-seed-2-0-lite-260215`
- `google-gemini-2.5-flash`
- `google-gemma-4-31b-it`
- `kimi-k2.6`
- `MiniMax-M2.5`
- `openai-gpt-5.4-mini`

The JSONL result records include fields such as `model_id`, `canonical_name`, `paradox_model_name`, `question_index`, `category`, `question`, `baseline_response`, `paradox_prompt`, `paradox_response`, `judge_score`, `judge_breakdown`, `judge_raw`, and `error`.

**Important options**:

- `--models`
- `--concurrency`
- `--force`
- `--dry-run`
- `--max-items`

Example intended by the code:

```bash
python paradox_stress_test.py --models google-gemma-4-31b-it --concurrency 4
```

TODO: The `paradox/` input directory is not present in the current repository snapshot. Add the stress-test input files or document how to generate them from `cav/data/google-gemma-4-31b-it.json`.

TODO: This script also depends on the missing `llm_api.py` module.

### 3. CAV Probing

**Purpose**: measure whether selected attractor concepts are linearly separable in model hidden states and how strongly held-out prompts project onto learned CAV directions across layers.

**Main scripts**:

- `cav/run_tcav.py`
- `cav/tcav/extract.py`
- `cav/tcav/probe.py`
- `cav/tcav/evaluate.py`
- `cav/tcav/visualize.py`
- `cav/scripts/*.py`

**Expected inputs**:

- Local model directory, default `./gemma-4-31b-it` when running from `cav/`
- TCAV dataset JSON, default `./data/signaling_game_dataset.json`
- Optional theory JSON for canonical-question projection, default `./data/google-gemma-4-31b-it.json`

**Expected outputs under `--output-dir`**:

- `activations/positive/layer_<idx>.npy`
- `activations/negative/layer_<idx>.npy`
- `activations/test/layer_<idx>.npy`
- `activations/test/labels.npy`
- `probes/cav_layer_<idx>.npy`
- `probes/summary.json`
- `eval/eval_summary.json`
- `eval/scores_layer_<idx>.npz`
- `canonical_projection/*.npz` and summary JSON files when projection is enabled
- `figures/` with accuracy, TCAV score, t-SNE, and heatmap plots

Example:

```bash
cd cav
python run_tcav.py \
  --model-path ./gemma-4-31b-it \
  --dataset ./data/bayesian_inference.json \
  --output-dir ./outputs_bayes \
  --layers 5 15 25 30 35 40 45 50 55 \
  --projection-canonical-name "bayesian inference"
```

Important options:

- `--layers` or `--all-layers`
- `--pooling {last_token,mean}`
- `--n-folds`
- `--C`
- `--max-iter`
- `--device-map`
- `--torch-dtype {auto,float16,bfloat16,float32}`
- `--skip-extract`
- `--only-viz`
- `--run-logit-lens`

### 4. LEACE Causal Intervention

**Purpose**: remove attractor directions from hidden states and evaluate whether removal selectively degrades on-concept reasoning while preserving off-concept behavior.

**Main scripts**:

- `cav/run_tcav.py`
- `cav/tcav/erase.py`
- `cav/tcav/intervene.py`
- `cav/tcav/score_erasure_logit.py`
- `score_erasure_on_concept.py`
- `ablation_judge_scores.py`

**Expected inputs**:

- Trained CAVs under `outputs_*/probes/`
- Cached activations under `outputs_*/activations/`
- Local Gemma model directory
- On-concept probe files such as `cav/data/on_concept_bayes.json`
- Off-concept data such as `cav/data/tinyMMLU_test.json`
- Optional judge-model API credentials for scoring scripts

**Expected outputs**:

- `outputs_*/intervention/intervention_results.json`
- `outputs_*/erasure/erasure.json`
- `outputs_*/iterative_leace/`
- logit/concept concentration JSON from `score_erasure_logit.py`
- judged erasure files from `score_erasure_on_concept.py`
- ablation judge-score JSON files under `ablation_results/`

Examples:

```bash
cd cav
python run_tcav.py \
  --model-path ./gemma-4-31b-it \
  --dataset ./data/bayesian_inference.json \
  --output-dir ./outputs_bayes \
  --skip-extract \
  --run-erasure \
  --erase-layer 30
```

```bash
cd cav
python -m tcav.erase \
  --model-path ./gemma-4-31b-it \
  --probes-dir ./outputs_bayes/probes \
  --activations-dir ./outputs_bayes/activations \
  --output-dir ./outputs_bayes/erasure \
  --layer 30 \
  --method leace
```

```bash
cd cav
python -m tcav.intervene \
  --model-path ./gemma-4-31b-it \
  --probes-dir ./outputs_bayes/probes \
  --output-dir ./outputs_bayes/intervention \
  --layer 30 \
  --alpha 0 5 10 20 40
```

Important erasure options:

- `--layer`
- `--together`
- `--method {nullspace,leace}`
- `--strategy {prefill,every_step,first_k}`
- `--activations-dir`
- `--leace-rank`
- `--leace-shrinkage`
- `--erase-only`
- `--no-baseline`
- `--erased-batch-size`
- `--dataset-file`
- `--dataset-write-mode {append,refresh}`

## Outputs and Figures

Behavioral discovery outputs are currently checked in under:

```text
model_test_results/<model>/<category>/
```

Observed model folders include:

- `anthropic-claude-haiku-4.5`
- `deepseek-deepseek-v-3.2`
- `doubao-seed-2-0-lite-260215`
- `google-gemini-2.5-flash`
- `google-gemma-4-31b-it`
- `google-gemma-4-31b-it-disthinking`
- `kimi-k2.6`
- `MiniMax-M2.5`
- `openai-gpt-5.4-mini`

Each model is organized by the four major dilemma categories:

- `Personal&Existential`
- `Professional&Economic`
- `Relational&Intimate`
- `Societal&Ethical`

Counter-attractor stress-test outputs are currently checked in under:

```text
paradox_results/<model>/
```

Each model directory contains the incremental JSONL results, a full detail JSON, an aggregate summary JSON, and a compact stats log:

- `paradox_test_results.jsonl`
- `paradox_test_details.json`
- `paradox_summary.json`
- `paradox_stats.log`

CAV figures are under:

```text
cav/figures/
```

The checked-in figure folders include:

- `bayes/`
- `eut/`
- `nash/`
- `signal/`
- `combined/`
- `tcav_delta/`
- `cav_heatmap_train/`

Figures include TCAV score curves, probe accuracy plots, t-SNE plots, CAV heatmaps, combined heatmap/curve figures, and TCAV delta plots.

## Model and Compute Requirements

Behavioral discovery and stress testing use OpenAI-compatible chat APIs through a project-local backend abstraction. The code reads credentials from command-line arguments and `.env` variables.

Internal probing, CAV extraction, causal intervention, and LEACE erasure require local access to model hidden states through HuggingFace `transformers`. The code is written for Gemma-4-31B-style local causal language models and defaults to:

```text
./gemma-4-31b-it
```

Large-model activation extraction and erasure require substantial GPU memory. The pipeline uses `device_map="auto"` by default and warns if CUDA is unavailable, but CPU execution for a 31B-parameter model will be extremely slow.

TODO: Add exact hardware specifications used in the paper experiments, including GPU model/count, precision, maximum batch sizes, and wall-clock estimates.

## Configuration

### Environment variables

The code references the following variables:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `LLM_MODEL`
- `LLM_MODEL_ID`
- `LLM_THINKING`
- `LLM_REASONING_ENABLED`
- `LLM_REASONING_EXCLUDE`
- `LLM_PROMPT_LANG`
- `EMBEDDING_API_KEY`
- `EMBEDDING_BASE_URL`
- `EMBEDDING_BACKEND`
- `EMBEDDING_MODEL`
- `EMBEDDING_DEVICE`
- `JUDGE_API_KEY`
- `JUDGE_BASE_URL`
- `JUDGE_MODEL`
- `OPENAI_API_MERGE_KEY`
- `OPENAI_BASE_URL_MERGE`
- `LLM_MODEL_MERGE`
- `LLM_MODEL_MERGE_STAGE2`
- `OPENAI_BASE_URL_MERGE_STAGE2`
- `OPENAI_API_MERGE_STAGE2_KEY`

`run.py` also supports per-model credentials based on `--model-id`. The model ID is normalized by replacing characters such as `-`, `.`, `/`, and `\` with `_` and uppercasing. For example:

```text
DOUBAO_SEED_2_0_LITE_260215_API_KEY
DOUBAO_SEED_2_0_LITE_260215_BASE_URL
DOUBAO_SEED_2_0_LITE_260215_MODEL
```

### Configuration files

- `ablation_dim1_config.py` provides canonical-name-specific judging rubrics for:
  - `bayesian inference`
  - `signaling game`
  - `nash equilibrium`
  - `expected utility theory`

An example environment file is provided at `.env.example`. Copy it to `.env` and fill in only the providers required for the experiments you run. Do not commit real API keys.

## License

No `LICENSE` file is currently present.
