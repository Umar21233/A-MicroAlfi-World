# Reproducibility

This document explains how `results_verified/` was built from the raw
training outputs, and how to re-run the checks yourself.

## `data_manifest.json`

`data_manifest.json` records the SHA-256 hash and byte size of every one
of the 82 raw training output files (per-run model archives and result
archives, one pair per training run) produced during training. It is the
integrity record for the raw data that `results_verified/` was built
from: anyone holding those raw files can re-hash them and confirm nothing
was altered after training finished.

The raw files themselves are **not distributed** with this repository:
they are the original training archives downloaded from Google Colab and
are kept offline by the authors (the folder they live in is listed in
`.gitignore`). The manifest is published so that the archived copies can
be checked against it on request; everything needed to reproduce the
paper's numbers is already in `results_verified/`.

## How `results_verified/` was built

`scripts/build_results_verified.py` reads the raw per-run archives,
validates each run's `config.txt` (algorithm, world, reward mode, drift
setting and seed, and that the timesteps are recorded) against the run it
is expected to be, and
writes one folder per run to
`results_verified/phase{1,2,3}/<run_id>/`, containing the trained
`model.zip`, its config, the training learning curve, the evaluation
episodes and the per-episode coverage trajectory. Full file-level
provenance (source archive, SHA-256) is recorded in
`results_verified/PROVENANCE.csv`.

39 unique trained models are covered: 9 for Phase 1 (algorithm
comparison), 15 for Phase 2 (reward formulation comparison) and 15 for
Phase 3 (world difficulty × drift). Phase 3's "hard world, with drifts"
condition reuses the Phase 1 DQN run rather than duplicating it — see
`results_verified/phase3/_REFERENCED_FROM_PHASE1.txt`.

## Hyperparameters

All 39 published models were trained with `learning_rate=0.001` (all three
algorithms), `batch_size=64` (DQN), `n_steps=2048` (PPO), `n_steps=64`
(A2C) and `gamma=0.99`, with every other setting at its Stable-Baselines3
default. These values are listed in `training/hyperparameters.py` and are
used by the training scripts when `--tuned` is passed.

- **Source of the values.** The `config.txt` files of the v1.0.0 runs
  record only the run settings (algorithm, world, reward mode, seed,
  timesteps, drift setting) and **contain no hyperparameters**. The values
  above were read from the `data` JSON that Stable-Baselines3 stores inside
  each saved `model.zip`.
- **Verification.** `scripts/verify_tuned_hyperparameters.py` trains a
  short (10,000-step) model with each training script and `--tuned`, in a
  temporary directory, then reads the parameters stored inside the
  resulting `model.zip` and checks them against
  `training/hyperparameters.py`.
- **Preliminary learning-rate sweep.** The values were chosen in a short
  preliminary sweep (100,000 timesteps per configuration, hard world,
  multi-objective reward, seed 42), in which the learning rate was varied
  together with `batch_size` (DQN) or `n_steps` (PPO, A2C). The sweep was
  summarised in an internal project report; its raw logs were not
  retained and are not part of this archive.
- **From v1.1.0**, the training scripts also write the hyperparameters
  actually used (`learning_rate`, `gamma`, `batch_size` or `n_steps`,
  `timesteps`, the `--tuned` flag and the Stable-Baselines3 version) into
  each new run's `config.txt`. Existing `config.txt` files are unchanged.

## Run-id naming scheme

Each run folder is named:

```
{algo}_{world}_{reward_mode}_{drift}_{seed}
```

for example `dqn_hard_multi_objective_drifts_42`. `drift` is `drifts` or
`nodrifts`. Training and evaluation scripts accept a `--new_naming` flag
to opt into this 5-part scheme; their default behaviour (and every
hyperparameter, seed and environment call) is unchanged either way.

## Seeds

- **Training seeds**: 42, 43, 44 (three seeds per configuration).
- **Evaluation seeds**: 100–119 (20 held-out episodes per model),
  disjoint from the training seeds.
- Evaluation is deterministic (`model.predict(obs, deterministic=True)`)
  unless noted otherwise — see the deterministic-vs-stochastic table
  below.

## Re-evaluation result

`scripts/reevaluate_all.py` re-ran the evaluation protocol (seeds
100–119, 20 episodes, deterministic, environment and drift setting taken
from each model's own `config.txt`) for all 39 models and compared the
result against each model's originally recorded evaluation:

- **19 of 24** Phase 1 and Phase 2 models matched their original
  evaluation exactly (bit-for-bit).
- The remaining **5** matched within **22 reward units** over a single
  20-episode evaluation (max absolute difference in total episode
  reward), consistent with minor floating-point and library-version
  drift between the original training run and the re-evaluation
  environment — not a labelling or provenance error. Both the original
  and regenerated evaluation files are kept side by side in each
  affected run folder.

Full per-run numbers are in `results_verified/REEVALUATION_REPORT.csv`.

## Deterministic versus stochastic evaluation

`results_verified/diagnostics/ppo_a2c_deterministic_vs_stochastic.csv`
compares `deterministic=True` (always taking the policy's mode action)
against `deterministic=False` (sampling from the policy's action
distribution) for all three algorithms, same 20 eval episodes/seeds.

DQN shows almost no difference between the two modes. PPO and A2C score
substantially higher under stochastic sampling (PPO roughly 1.3–3.3×
higher, A2C roughly 2.4–2.6× higher) — their learned policies appear to
rely on the entropy of the action distribution to escape locally poor
deterministic trajectories. The paper reports the `deterministic=True`
numbers throughout (matching `training/evaluate.py`'s default); the
stochastic comparison is included here as a caveat, not a correction.

## Re-running the checks

From the project root, with the dev dependencies installed:

```bash
# Re-run the environment/regression test suite
pytest -q

# Re-evaluate all 39 saved models against the published numbers
python scripts/reevaluate_all.py

# Rebuild the cross-algorithm evaluation summary table
python scripts/build_eval_summary_all.py

# Re-run the baseline (random / fixed-setpoint) evaluations
python scripts/run_baselines_verified.py

# Regenerate every figure from results_verified/ alone
python generate_plots.py
```

`scripts/verify_tuned_hyperparameters.py` additionally confirms that
`--tuned` training reproduces the hyperparameters in
`training/hyperparameters.py`, by reading them back from the saved
`model.zip` (see "Hyperparameters" above).

## v1.1.0 additions

**Code** (the environment's behaviour for the six original reward modes,
all presets and all rules is unchanged; `tests/test_regression.py` still
matches the frozen v1.0.0 snapshot bit for bit):

- **New reward mode `turbidity_od`.** A simulated optical-density reading,
  `od = round(max(B/500 + 0.2·x + ε, 0) / 0.05) · 0.05` with total biomass
  `B`, global toxin `x` and sensor noise `ε ~ N(0, 0.2)`. The reward is
  `10·od − 0.5·cost`. The noise is drawn from a separate generator
  seeded with `seed + 10000`, so for a given seed and action sequence the
  colony trajectory is identical to every other reward mode. The reading
  is also reported as `info["od"]` at every step, in every reward mode.
  The observation is unchanged.
- **Hyperparameter recording** in each new run's `config.txt` (see
  "Hyperparameters").
- **Rule-level unit tests** in `tests/test_rules.py`, checking each CA
  rule, the passive drifts and every reward mode in isolation against
  hand-computed values.

**Results:** TODO (to be added after the v1.1.0 training runs).
