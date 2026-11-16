# Post-Training for Chinese Math LLMs: Algorithms and Verifiable Evaluation

[中文](README.md) | English

A post-training pipeline in which every stage is explicitly specified and independently checkable:

parametric problem generation → strict three-state verifier → LoRA-SFT (assistant-only loss) →
three controlled preference sets → DPO (SFT reference model frozen explicitly) →
sequence-level KL diagnostics → generation evaluation on four generalization subsets.

The distinctive part is that the evaluation pipeline itself is treated as an estimable object of study:
identifiability of preference signals, paired inference under pseudo-replication, and correction of
verifier errors. The project started from a real failure reproduction — reward margin increased
monotonically while generation accuracy degraded — which is explained as a necessary consequence of
three systematic biases rather than a hyper-parameter issue.

## Three validation layers, kept strictly separate

| Layer | What actually runs | Scope |
|---|---|---|
| Algorithm layer | A 7-dimensional log-linear policy with analytic gradients, trained on CPU with real SFT maximum likelihood and DPO gradient descent | Validates objective, gradient, KL, reward margin, beta and reference anchoring; not a weight-training result |
| Weight layer | CPU pilot on the full Qwen3-0.6B weights with an explicitly reduced protocol | Shows the chain is executable end to end; scale is recorded in `configs/model_pilot.yaml` |
| Full protocol layer | 256 tokens, 303 problems, four generalization subsets | Does not finish on CPU; 9 metrics stay `pending_model_run` until a GPU run |

The three layers never stand in for one another.

## Quick start

The algorithm and research layers use only the Python standard library — no GPU, no torch.

```bash
python -m src.run_all --stage research     # data + algorithm lab + three sub-contributions + reports
python -m src.run_all --stage algo         # algorithm lab only
python -m src.run_all --stage check        # three-round checks
python -m tests.test_core -v               # unit tests only
python run_model_pycharm.py                # CPU pilot on real Qwen3-0.6B weights, ~8-12 min
```

The research stage takes about 8 seconds and produces:

- `data/` — 600 parametric Chinese math problems in 12 problem families, zero overlap across splits
- `reports/results.jsonl` — single source of truth: 194 records for the research stage, plus separate pilot records
- `reports/research_report.md`, `resume_bullets.md`, `resume_rewrite.md`, `algorithm_interview.md` — all rendered from `results.jsonl`
- `reports/algo_lab_curves.json`, `algo_lab_curve.svg` — real training curves
- `reports/tech_report.html` (self-contained, 11 tables, 4 inline SVG figures) and its A4 PDF version
- `reports/check_report.json` — three-round check results

## Repository layout

| Path | Contents |
|---|---|
| `src/core/expressions.py` | Exact parsing of a restricted polynomial grammar; parse failures raise explicitly |
| `src/core/verifier.py` | Three-state verifier, including a research control that reproduces the legacy defect |
| `src/core/data_gen.py` | 12 problem families, unique parameters, two-path oracle cross-validation |
| `src/core/splits.py` | Family-wise splitting plus parameter-signature leakage checks |
| `src/core/preferences.py` | Three preference-pair sets: shortcut / deconfounded / length-reversed |
| `src/core/results.py` | Single source of truth and report rendering with consistency checks |
| `src/model/algo_lab.py` | CPU SFT → DPO lab: analytic gradients, exact KL, three control groups, beta sweep, anchor control |
| `src/model/pilot.py` | CPU pilot on real Qwen3-0.6B weights; environment and adapter hashes are persisted |
| `src/model/train_sft.py`, `train_dpo.py` | LoRA-SFT and DPO with an explicit frozen reference |
| `src/research/identifiability.py` | Sub-contribution 1: surface-feature AUC, SI, loss invariance |
| `src/research/cluster_inference.py` | Sub-contribution 2: ICC, design effect, cluster bootstrap, McNemar, power |
| `src/research/verifier_bias.py` | Sub-contribution 3: FPR/FNR correction, three-verifier latent-class EM |
| `tests/run_three_round_checks.py` | Three-round checks |

## Scope and honest boundaries

- `algo_lab` measured records come from a genuinely trained 7-dimensional analytic policy on CPU. They
  validate the DPO objective and optimisation behaviour; they are not weight-training results.
- `model_pilot` measured records come from a reduced CPU protocol on real Qwen3-0.6B weights. They show
  the pipeline is executable, and are not used for capability claims.
- All 9 metrics that require full-protocol Base / SFT / DPO comparison remain `pending_model_run`.
- Legacy loss and perplexity figures that cannot be reproduced from saved adapters are not used as
  results in this project.

## Three-round checks

1. Full syntax compilation plus 41 unit tests covering expressions, verifier states, data leakage,
   preference de-confounding, statistical estimators, prompt masking, model-layer static assertions,
   zero-dependency configuration and gradient finite-difference checks.
2. Every number in reports and interview documents is traced back to `results.jsonl`; the HTML report is
   re-rendered and compared byte for byte; data SHA256 and single-source-of-truth consistency are checked.
3. Assertions on how each of the 8 critical issues is addressed, the three sub-contributions, measured pilot records,
   report section completeness, and the integrity of the 134-file reference snapshot.
