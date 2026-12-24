"""
calibrate_od_reading.py -- How well does a simulated OD reading track biomass?

Collects states from five controllers in the hard world with drifts
(evaluation seeds 100-119, 200-step episodes), taking every 5th step's state
(step 0 at reset, then 5, 10, ..., 200, until the episode ends):

    fixed_setpoint   the rule-based controller
    do_nothing       action 0 at every step
    dqn_phase1_42    published multi-objective DQN (phase1, seed 42), deterministic
    random_rng50     uniform random actions, one numpy default_rng(50) for the whole run
    random_rng51     uniform random actions, one numpy default_rng(51) for the whole run

For every state: b = total biomass / 500, x = global toxin, c = coverage.
The OD reading used by the turbidity_od reward is then simulated offline:

    od = round(max(b + 0.2*x + N(0, 0.2), 0) / 0.05) * 0.05

with noise from numpy default_rng(7), repeated 20 times. Reported: the mean
(and SD) over the 20 repeats of Pearson r(od, b), and r(c, b), pooled over
all controllers and per controller.

Output: results_verified/statistics/od_calibration.csv

Usage (from project root):
    python scripts/calibrate_od_reading.py
"""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

from envs.alphae_world_env_v2 import (  # noqa: E402
    AlphaeWorldEnvV2, OD_BIOMASS_SCALE, OD_TOXIN_WEIGHT, OD_NOISE_STD, OD_QUANTUM,
)
from agents.random_agent_v2 import WORLD_PRESETS  # noqa: E402
from agents.fixed_setpoint_agent_v2 import fixed_setpoint_policy_v2  # noqa: E402

EVAL_SEEDS = range(100, 120)
MAX_STEPS = 200
EVERY = 5
N_REPEATS = 20
NOISE_SEED = 7
DQN_PATH = PROJECT_ROOT / "results_verified" / "phase1" / \
    "dqn_hard_multi_objective_drifts_42" / "model.zip"
OUT_PATH = PROJECT_ROOT / "results_verified" / "statistics" / "od_calibration.csv"


def collect(policy):
    """policy(obs) -> action. Returns array of (b, x, coverage) rows."""
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"], max_steps=MAX_STEPS)
    rows = []
    for seed in EVAL_SEEDS:
        obs, _ = env.reset(seed=seed)
        done = False
        while True:
            if env.step_count % EVERY == 0:
                rows.append((float(env.biomass.sum()) / OD_BIOMASS_SCALE,
                             float(env.global_state[5]),
                             float(np.mean(env.biomass > 0.05))))
            if done:
                break
            obs, _, term, trunc, _ = env.step(policy(obs))
            done = term or trunc
    return np.array(rows)


def make_random(seed):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(11))


def main():
    dqn = DQN.load(str(DQN_PATH))
    controllers = {
        "fixed_setpoint": fixed_setpoint_policy_v2,
        "do_nothing": lambda obs: 0,
        "dqn_phase1_42": lambda obs: int(dqn.predict(obs, deterministic=True)[0]),
        "random_rng50": make_random(50),
        "random_rng51": make_random(51),
    }
    states = {name: collect(policy) for name, policy in controllers.items()}
    pooled = np.vstack(list(states.values()))
    labels = np.concatenate([[name] * len(s) for name, s in states.items()])

    # 20 noise repeats over the pooled states, one generator for all of them
    rng = np.random.default_rng(NOISE_SEED)
    b, x, c = pooled[:, 0], pooled[:, 1], pooled[:, 2]
    corr = {name: [] for name in ["pooled", *states]}
    for _ in range(N_REPEATS):
        raw = b + OD_TOXIN_WEIGHT * x + rng.normal(0.0, OD_NOISE_STD, size=len(b))
        od = np.round(np.maximum(raw, 0.0) / OD_QUANTUM) * OD_QUANTUM
        corr["pooled"].append(np.corrcoef(od, b)[0, 1])
        for name in states:
            m = labels == name
            corr[name].append(np.corrcoef(od[m], b[m])[0, 1] if b[m].std() > 0 else np.nan)

    rows = []
    for name in ["pooled", *states]:
        m = np.ones(len(b), bool) if name == "pooled" else labels == name
        r_cov = np.corrcoef(c[m], b[m])[0, 1] if b[m].std() > 0 and c[m].std() > 0 else np.nan
        rows.append({
            "controller": name,
            "n_states": int(m.sum()),
            "mean_b": round(float(b[m].mean()), 4),
            "mean_toxin": round(float(x[m].mean()), 4),
            "r_od_b_mean": round(float(np.nanmean(corr[name])), 4),
            "r_od_b_sd": round(float(np.nanstd(corr[name])), 4),
            "r_coverage_b": round(float(r_cov), 4),
            "n_noise_repeats": N_REPEATS,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'controller':<16}{'n':>6}{'mean b':>9}{'r(od,b)':>10}{'sd':>8}{'r(cov,b)':>10}")
    for r in rows:
        print(f"{r['controller']:<16}{r['n_states']:>6}{r['mean_b']:>9.4f}"
              f"{r['r_od_b_mean']:>10.4f}{r['r_od_b_sd']:>8.4f}{r['r_coverage_b']:>10.4f}")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
