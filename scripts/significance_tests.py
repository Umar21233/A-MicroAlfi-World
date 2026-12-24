"""
significance_tests.py -- Regenerate the Phase 3 cross-evaluation episodes and
re-run the paper's 15 paired significance tests.

1. Regenerates per-episode results (reward, final biomass, final coverage,
   extinction) of all 18 Phase 3 DQN models (presets easy/medium/hard x
   trained with/without drift x training seeds 42-44), each evaluated in BOTH
   drift conditions on evaluation seeds 100-119 (deterministic), plus the
   fixed setpoint controller in all 6 preset x drift conditions. The hard,
   with-drift models are the Phase 1 DQN runs (see
   results_verified/phase3/_REFERENCED_FROM_PHASE1.txt).
   As a consistency check, each model's episodes in its own training
   condition are compared with its published eval.csv, and the fixed
   setpoint episodes with results_verified/baselines/ (both rounded to 4
   decimals).

2. Runs the paper's 15 two-sided Wilcoxon signed-rank tests (Table 10):
   evaluation seeds are the paired units (n = 20), a learned controller's value for a
   seed is the mean over its 3 training seeds, and p-values are Holm-corrected
   across the 15 tests. The Phase 1 PPO and Phase 2 turbidity episodes are
   read from their eval.csv files in results_verified.

   The p-values are exact: with 20 pairs, no zero differences and no tied
   absolute differences, the null distribution of the signed-rank statistic
   is enumerated directly (the same exact test scipy.stats.wilcoxon uses by
   default for n <= 50), so no extra dependency is needed. W is reported as
   min(W+, W-).

Outputs (results_verified/statistics/):
    phase3_crosseval_episodes.csv   per-episode results, DQN + fixed setpoint
    significance_tests.csv          the 15 tests

Usage (from project root):
    python scripts/significance_tests.py
"""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

from envs.alphae_world_env_v2 import AlphaeWorldEnvV2  # noqa: E402
from agents.random_agent_v2 import WORLD_PRESETS  # noqa: E402
from agents.fixed_setpoint_agent_v2 import fixed_setpoint_policy_v2  # noqa: E402

VERIFIED = PROJECT_ROOT / "results_verified"
STATS = VERIFIED / "statistics"
OUT_EPISODES = STATS / "phase3_crosseval_episodes.csv"
OUT_TESTS = STATS / "significance_tests.csv"

PRESETS = ["easy", "medium", "hard"]
CONDS = ["drift", "nodrift"]
TRAIN_SEEDS = [42, 43, 44]
EVAL_SEEDS = list(range(100, 120))


# -- Episode generation ---------------------------------------------------------

def model_path(preset, train):
    def path(seed):
        if preset == "hard" and train == "drift":
            return VERIFIED / "phase1" / f"dqn_hard_multi_objective_drifts_{seed}" / "model.zip"
        token = "drifts" if train == "drift" else "nodrifts"
        return VERIFIED / "phase3" / f"dqn_{preset}_multi_objective_{token}_{seed}" / "model.zip"
    return path


def run_episodes(policy, preset, cond):
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS[preset],
                           reward_mode="multi_objective", no_drifts=(cond == "nodrift"))
    out = []
    for seed in EVAL_SEEDS:
        obs, info = env.reset(seed=seed)
        total, done, term = 0.0, False, False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            total += r
            done = term or trunc
        out.append({"eval_seed": seed, "reward": total,
                    "biomass": float(env.biomass.sum()),
                    "coverage": float(obs[9]), "extinct": bool(term)})
    return out


def regenerate():
    rows = []
    for preset in PRESETS:
        for train in CONDS:
            for seed in TRAIN_SEEDS:
                model = DQN.load(str(model_path(preset, train)(seed)))
                policy = lambda obs, m=model: int(m.predict(obs, deterministic=True)[0])  # noqa: E731
                for ev in CONDS:
                    for ep in run_episodes(policy, preset, ev):
                        rows.append({"controller": "dqn", "preset": preset, "train": train,
                                     "eval": ev, "train_seed": seed, **ep})
        for ev in CONDS:
            for ep in run_episodes(fixed_setpoint_policy_v2, preset, ev):
                rows.append({"controller": "fixed_setpoint", "preset": preset, "train": "",
                             "eval": ev, "train_seed": "", **ep})
    return rows


def compare_with_published_eval(rows):
    """Max |diff| between each model's episodes in its own training condition
    and that model's published eval.csv (rounded to 4 decimals there)."""
    worst = {"reward": 0.0, "biomass": 0.0}
    n = 0
    for preset in PRESETS:
        for train in CONDS:
            for seed in TRAIN_SEEDS:
                path = model_path(preset, train)(seed).parent / "eval.csv"
                with open(path, newline="") as f:
                    pub = list(csv.DictReader(f))
                mine = [r for r in rows if r["controller"] == "dqn" and r["preset"] == preset
                        and r["train"] == train and r["eval"] == train and r["train_seed"] == seed]
                assert len(pub) == len(mine) == len(EVAL_SEEDS)
                for p, m in zip(pub, mine):
                    worst["reward"] = max(worst["reward"], abs(float(p["total_reward"]) - m["reward"]))
                    worst["biomass"] = max(worst["biomass"], abs(float(p["final_biomass"]) - m["biomass"]))
                    n += 1
    return worst, n


def compare_fsp_with_baselines(rows):
    worst = 0.0
    for preset in PRESETS:
        for ev in CONDS:
            token = "drifts" if ev == "drift" else "nodrifts"
            path = VERIFIED / "baselines" / f"fixed_setpoint_{preset}_multi_objective_{token}.csv"
            with open(path, newline="") as f:
                base = [float(r["total_reward"]) for r in csv.DictReader(f)]
            mine = [r["reward"] for r in rows if r["controller"] == "fixed_setpoint"
                    and r["preset"] == preset and r["eval"] == ev]
            worst = max(worst, max(abs(a - b) for a, b in zip(base, mine)))
    return worst   # baselines files are rounded to 4 decimals


# -- Statistics -------------------------------------------------------------------

def wilcoxon_exact(d):
    """Two-sided exact Wilcoxon signed-rank test. Returns (W=min(W+,W-), p)."""
    d = np.asarray(d, dtype=float)
    if np.any(d == 0):
        raise ValueError("zero differences present; exact test as implemented assumes none")
    a = np.abs(d)
    if len(np.unique(a)) != len(a):
        raise ValueError("tied |differences| present; exact test as implemented assumes none")
    n = len(d)
    ranks = np.empty(n)
    ranks[np.argsort(a)] = np.arange(1, n + 1)
    w_plus = int(ranks[d > 0].sum())
    w_minus = n * (n + 1) // 2 - w_plus
    # Null distribution of W+: number of subsets of {1..n} with each rank sum
    max_sum = n * (n + 1) // 2
    counts = np.zeros(max_sum + 1, dtype=object)
    counts[0] = 1
    for k in range(1, n + 1):
        counts[k:] = counts[k:] + counts[:-k].copy()
    total = 2 ** n
    w = min(w_plus, w_minus)
    p = min(1.0, 2 * float(sum(counts[: w + 1])) / total)
    return float(w), p


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[idx]))
        adjusted[idx] = running
    return adjusted


def per_seed_mean(values_by_train_seed):
    """{train_seed: [20 values in eval-seed order]} -> array of 20 means."""
    return np.mean(np.array(list(values_by_train_seed.values())), axis=0)


def eval_csv_column(run_dir_pattern, column):
    out = {}
    for seed in TRAIN_SEEDS:
        with open(VERIFIED / run_dir_pattern.format(seed=seed) / "eval.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["episode"]) for r in rows] == list(range(1, 21))
        out[seed] = [float(r[column]) for r in rows]
    return out


def build_tests(rows):
    def dqn(preset, train, ev, col="reward"):
        return per_seed_mean({s: [r[col] for r in rows if r["controller"] == "dqn"
                                  and r["preset"] == preset and r["train"] == train
                                  and r["eval"] == ev and r["train_seed"] == s]
                              for s in TRAIN_SEEDS})

    def fsp(preset, ev):
        return np.array([r["reward"] for r in rows if r["controller"] == "fixed_setpoint"
                         and r["preset"] == preset and r["eval"] == ev])

    ppo = per_seed_mean(eval_csv_column("phase1/ppo_hard_multi_objective_drifts_{seed}",
                                        "total_reward"))
    turb_bio = per_seed_mean(eval_csv_column("phase2/dqn_hard_turbidity_drifts_{seed}",
                                             "final_biomass"))
    cond_name = {"drift": "drift", "nodrift": "no drift"}

    tests = [
        ("Phase 1: PPO (deterministic) vs fixed setpoint", "reward",
         ppo - fsp("hard", "drift")),
        ("Phase 1: DQN vs PPO (deterministic)", "reward",
         dqn("hard", "drift", "drift") - ppo),
        ("Phase 2: multi-objective vs turbidity reward", "final biomass",
         dqn("hard", "drift", "drift", "biomass") - turb_bio),
    ]
    for preset in PRESETS:
        for cond in ("nodrift", "drift"):
            tests.append((f"Phase 3: DQN vs fixed setpoint ({preset}, {cond_name[cond]})",
                          "reward", dqn(preset, cond, cond) - fsp(preset, cond)))
    for preset in PRESETS:
        for ev in ("nodrift", "drift"):
            where = "without drift" if ev == "nodrift" else "with drift"
            tests.append((f"Cross-eval: drift-trained vs static-trained ({preset}, evaluated {where})",
                          "reward", dqn(preset, "drift", ev) - dqn(preset, "nodrift", ev)))

    results = []
    for name, metric, d in tests:
        w, p = wilcoxon_exact(d)
        results.append({"comparison": name, "metric": metric, "n_pairs": len(d),
                        "mean_diff": float(np.mean(d)), "median_diff": float(np.median(d)),
                        "n_positive": int(np.sum(d > 0)), "W": w, "p": p})
    adjusted = holm(np.array([r["p"] for r in results]))
    for r, ph in zip(results, adjusted):
        r["p_holm"] = float(ph)
    return results


def main():
    rows = regenerate()
    fields = ["controller", "preset", "train", "eval", "train_seed", "eval_seed",
              "reward", "biomass", "coverage", "extinct"]
    with open(OUT_EPISODES, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    worst, n = compare_with_published_eval(rows)
    print(f"DQN episodes in their own training condition vs published eval.csv "
          f"({n} episodes, 4 dp): max |diff| reward = {worst['reward']:.3g}, "
          f"biomass = {worst['biomass']:.3g}")
    print(f"Fixed setpoint vs results_verified/baselines (4 dp): "
          f"max |diff| reward = {compare_fsp_with_baselines(rows):.3g}")

    results = build_tests(rows)
    with open(OUT_TESTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print("\nWilcoxon signed-rank tests (two-sided, exact; Holm across 15):")
    print(f"{'comparison':<78}{'median':>10}{'n+':>4}{'W':>6}{'p':>11}{'p_holm':>11}")
    for r in results:
        print(f"{r['comparison']:<78}{r['median_diff']:>10.2f}{r['n_positive']:>4}"
              f"{r['W']:>6.0f}{r['p']:>11.3g}{r['p_holm']:>11.3g}")
    print(f"\nWrote {OUT_EPISODES}\nWrote {OUT_TESTS}")


if __name__ == "__main__":
    main()
