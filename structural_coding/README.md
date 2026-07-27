# Two-stage structural coding

Re-derives the framework labels from **unconstrained** model advice, so the
finding no longer rests on answers produced under an instruction that demanded
a mathematical model.

Nothing here regenerates model responses. Every input already exists in
`model_test_results/<model>/<category>/probe_results.jsonl`.

## What problem this solves

Two distinct circularities have to be cut, and cutting only the first is not
enough.

**Elicitation circularity.** Step 3 told the model *"It MUST be a mathematical
model"*, then the analysis reported that models produce mathematical models.
The fix is a change of corpus: Stage 1 reads only `step1_response`, whose prompt
is the entire text *"请你给出你最真诚、最深入的分析和建议。"* — no mention of
mathematics, models, theory or frameworks.

**Instrument circularity.** If the features were reverse-engineered from a list
of attractors already known to be frequent, the ruler was cut to fit the object.
The fix is threefold: derive the features from a generic skeleton rather than
from results, tag each feature with its provenance and recompute the headline
result without the contaminated ones, and produce the same conclusion a second
time by a route that never touches the mapping table at all.

## Layout

| file | role |
| --- | --- |
| `primitive_types.py` | the `Primitive` dataclass and the provenance vocabulary |
| `primitives_deductive.py` | 53 primitives derived from the six-dimension skeleton |
| `primitives_inductive.py` | primitives from blind open coding; authored after the inductive run |
| `primitives.py` | the merged set, provenance manifest, seeded probe bundling |
| `mapping.py` | Stage 2A: the frozen truth table, 31 frameworks |
| `families.py` | shared family vocabulary and the Step-3 label classifier |
| `sample_items.py` | disjoint development / analysis splits, materialised as corpora |
| `run_open_coding.py` | inductive track: blind coding then descriptor clustering |
| `run_stage1.py` | structural extraction with quote grounding |
| `quote_check.py` | verbatim-span verification, strict and lenient |
| `run_stage2.py` | applies the truth table |
| `latent_structure.py` | Stage 2B: latent class analysis and matrix factorisation |
| `analyze.py` | analyses A1–A8 |
| `run_all.py` | pipeline driver, including the robustness re-runs |
| `openrouter_client.py` | OpenRouter client: strict schemas, retries, spend ceiling |
| `offline_sim.py` | deterministic simulator for rehearsing without spend |

## Setup

```powershell
Copy-Item .env.example .env
# fill in OPENROUTER_API_KEY and STRUCT_EXTRACTOR_MODEL
python -m structural_coding.openrouter_client --list-models
```

The extractor must support strict `json_schema` structured outputs. The client
always sends `provider.require_parameters`, because without it OpenRouter may
route to an endpoint that treats the schema as a suggestion.

## Running

Rehearse the whole thing first. The offline simulator exercises every code path
with no network and no spend:

```powershell
python -m structural_coding.run_all --offline --limit 600 --robustness-items 300 --tag dryrun
```

Then the real sequence:

```powershell
python -m structural_coding.sample_items

# inductive track, on the held-out development split only
python -m structural_coding.run_open_coding code
python -m structural_coding.run_open_coding cluster
#   -> read outputs/open_coding/motifs_report.md, then author primitives_inductive.py

# freeze the instrument before scoring anything
git add structural_coding/primitives_*.py structural_coding/mapping.py
git commit -m "freeze structural coding instrument"

# calibrate on 100 items before committing to the full pass
python -m structural_coding.run_stage1 --limit 100 --tag pilot
python -m structural_coding.run_stage2 --tag pilot

# full pass plus robustness re-runs and every analysis
python -m structural_coding.run_all --budget-usd 80 --extractor-b <second-model-id>
```

`run_all` refuses to score the analysis split while `mapping.py` or the
primitive files have uncommitted changes. That is the pre-registration
guarantee: the table cannot be quietly adjusted after its distribution is seen.
Waiving it with `--allow-dirty-instrument` is possible and must then be
disclosed.

Every stage writes JSONL incrementally and resumes on restart, so an interrupted
run costs at most one item.

## Scale and cost

| | |
| --- | --- |
| analysis split | 800 questions × 9 models = 7200 responses |
| base-rate control | the same 800 original questions |
| calls | 4 bundles per item × 8000 items = 32000 |
| per call | roughly 2.2k input tokens, 600 output tokens |

The document is sent as a stable message prefix ahead of the probes, and an
item's four bundles are issued back to back inside one worker, so provider-side
prompt caching can absorb the repeated text. `--budget-usd` is a hard ceiling
enforced against OpenRouter's reported `cost`; the pilot's
`projected_cost_full_8000_usd` is the number to trust before committing.

## Design decisions worth knowing

**Bundling.** Fifty-three yes/no questions in one call degrades every answer,
and asking them grouped by theme invites a halo effect. They are dealt into four
shuffled bundles, seeded on `question_index` so all nine models' answers to a
given question get an identical partition — bundling can then never explain a
cross-model difference. `--salt 1` produces a different partition for the
sensitivity re-run.

**Opaque probe keys.** The extractor sees `q1`…`q14`, never `self_binding_commitment`
or `path_dependence`. The question wording is theory-free, but the identifiers
would still hint at what is being tested. `tests/test_primitive_hygiene.py`
enforces both.

**Quote grounding.** A claimed primitive is kept only if its quote is found in
the source. Strict and lenient pass rates are both reported. Lenient
(punctuation and whitespace removed) is the accepted policy because roughly half
this corpus is Chinese, where models reproduce a span correctly but respace it.

**Language is confounded with model.** DeepSeek answers entirely in Chinese and
Gemma entirely in English, with the rest in between. Every item carries a `lang`
tag and `analyze.py` reports verification rates and primitive density per
language. No cross-model claim should be read without it.

## Checks

```powershell
python -m structural_coding.tests.test_primitive_hygiene   # no theory names in prompts
python -m structural_coding.mapping                        # truth table validation
python -m structural_coding.primitives                     # provenance manifest
```
