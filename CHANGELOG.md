# Changelog

## v1.1.0

The simulator's behaviour for the six original reward modes, all presets
and all rules is unchanged: `tests/test_regression.py` still matches the
frozen v1.0.0 snapshot bit for bit, and all published models and results
are untouched.

### Added
- `turbidity_od` reward mode: a simulated optical-density reading
  (biomass/500 + 0.2 × toxin + N(0, 0.2) noise, quantised to 0.05), with
  noise from a separately seeded generator so colony dynamics are identical
  across reward modes. The reading is reported as `info["od"]` in every mode.
- Three DQN `turbidity_od` runs (hard world, drifts, seeds 42–44) in
  `results_verified/phase2/`, with `scripts/analyse_turbidity_od.py` and its
  summary and per-episode CSVs.
- `scripts/calibrate_od_reading.py`: correlation of the simulated OD reading
  and of coverage with biomass (`results_verified/statistics/od_calibration.csv`).
- `scripts/significance_tests.py`: regenerates the Phase 3 cross-evaluation
  episodes and the paper's 15 Wilcoxon signed-rank tests with Holm correction
  (`results_verified/statistics/`).
- `scripts/fig2_colony_dynamics.py`: the paper's new Fig. 2
  (`figures/paper/Fig2_colony_dynamics.png`).
- `tests/test_rules.py`: rule-level unit tests for every CA rule, the passive
  drifts and every reward mode (133 tests in total).
- Training scripts record the hyperparameters actually used, the
  Stable-Baselines3 version and the git commit in each new run's `config.txt`.
- `CHANGELOG.md`.

### Changed
- Paper figures renumbered to match the revised paper: `fig2`–`fig6` in
  `figures/paper/` are now `fig3`–`fig7`; the new Fig. 2 is
  `Fig2_colony_dynamics.png`.
- `docs/REPRODUCIBILITY.md`: corrected description of how hyperparameters
  were verified, notes on the preliminary sweep and the undistributed raw
  Colab outputs, and a v1.1.0 section.
- `CITATION.cff`: version 1.1.0 and DOI.
- `.gitignore`: also ignores `trained_models/`, `*.docx`, `paper-docs/` and
  local tool configuration.

## v1.0.0

Initial release accompanying the paper: the MicroAlfi World simulator
(`AlphaeWorldEnvV2`), random and fixed setpoint baselines, DQN/PPO/A2C
training and evaluation scripts, all 39 trained models with their verified
evaluation data in `results_verified/`, the SHA-256 manifest of the raw
training outputs, figure generation, and the environment property and
regression tests (57 tests).
