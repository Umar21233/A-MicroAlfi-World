"""
analyse_turbidity_od.py -- Analysis of the three DQN turbidity_od models (v1.1.0).

For results_verified/phase2/dqn_hard_turbidity_od_drifts_{42,43,44}/model.zip,
re-runs the standard evaluation protocol (hard world, drifts on, 20
episodes with seeds 100-119, deterministic actions) and reports:

  - mean and SD of the three seed means for: evaluation reward, final
    biomass, final coverage, Type B fraction, final mean local toxin;
    extinctions out of 60
  - action frequencies (% of all steps, pooled over the 60 episodes)
  - per-step Pearson correlation between info["od"] and total biomass,
    pooled over the 60 episodes
  - toxin share of the OD reading: mean(0.2 * global toxin) / mean(od),
    pooled over all steps

Per-episode metrics are defined exactly as in training/evaluate.py (final
coverage = obs[9], Type B fraction = obs[11], final mean local toxin over
living cells = obs[10]). SD of seed means uses np.std (ddof=0), the
convention used elsewhere in this repository.

Outputs:
    results_verified/phase2/turbidity_od_summary.csv
    results_verified/phase2/turbidity_od_episodes.csv

Usage (from project root):
    python scripts/analyse_turbidity_od.py
"""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
from stable_baselines3 import DQN  # noqa: E402

from envs.alphae_world_env_v2 import AlphaeWorldEnvV2, OD_TOXIN_WEIGHT  # noqa: E402
from agents.random_agent_v2 import WORLD_PRESETS  # noqa: E402
from training.evaluate import N_EPISODES, SEED_START  # noqa: E402

PHASE2_DIR = PROJECT_ROOT / "results_verified" / "phase2"
SEEDS = [42, 43, 44]
RUN_ID = "dqn_hard_turbidity_od_drifts_{seed}"
N_ACTIONS = 11
ACTION_NAMES = [
    "do nothing", "increase light", "decrease light", "increase CO2",
    "decrease CO2", "add nutrients", "adjust pH", "toxin filter",
    "radiation shield", "add humidity", "growth pulse",
]

EPISODE_METRICS = ["total_reward", "final_biomass", "final_coverage",
                   "type_b_fraction", "mean_toxin"]


def evaluate_model(seed):
    """Run the 20 evaluation episodes; return per-episode rows and per-step arrays."""
    model = DQN.load(str(PHASE2_DIR / RUN_ID.format(seed=seed) / "model.zip"))
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"],
                           reward_mode="turbidity_od", no_drifts=False)
    rows, od_steps, biomass_steps, toxin_term_steps = [], [], [], []

    for ep in range(N_EPISODES):
        eval_seed = SEED_START + ep
        obs, info = env.reset(seed=eval_seed)
        ep_reward, done, terminated = 0.0, False, False
        counts = np.zeros(N_ACTIONS, dtype=int)
        ep_od, ep_tox = [], []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            counts[action] += 1
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_od.append(info["od"])
            ep_tox.append(OD_TOXIN_WEIGHT * float(env.global_state[5]))
            biomass_steps.append(float(env.biomass.sum()))
            done = terminated or truncated
        od_steps.extend(ep_od)
        toxin_term_steps.extend(ep_tox)

        row = {
            "train_seed": seed, "episode": ep + 1, "eval_seed": eval_seed,
            "total_reward": round(ep_reward, 4),
            "final_biomass": round(info["total_biomass"], 4),
            "final_coverage": round(float(obs[9]), 4),
            "type_b_fraction": round(float(obs[11]), 4),
            "mean_toxin": round(float(obs[10]), 4),
            "extinct": bool(terminated),
            "steps": env.step_count,
            "mean_od": round(float(np.mean(ep_od)), 4),
            "mean_toxin_od_term": round(float(np.mean(ep_tox)), 4),
        }
        for a in range(N_ACTIONS):
            row[f"action_{a}_count"] = int(counts[a])
        rows.append(row)

    return rows, od_steps, biomass_steps, toxin_term_steps


def check_against_eval_csv(seed, rows):
    """Report whether the re-run matches the run folder's eval.csv rewards."""
    path = PHASE2_DIR / RUN_ID.format(seed=seed) / "eval.csv"
    if not path.exists():
        return "no eval.csv to compare"
    with open(path, newline="") as f:
        original = [float(r["total_reward"]) for r in csv.DictReader(f)]
    rerun = [r["total_reward"] for r in rows]
    diff = max(abs(a - b) for a, b in zip(original, rerun))
    return "matches eval.csv exactly" if diff == 0 else f"max |diff| vs eval.csv = {diff}"


def main():
    all_rows, od, bio, tox = [], [], [], []
    for seed in SEEDS:
        rows, o, b, t = evaluate_model(seed)
        print(f"seed {seed}: {check_against_eval_csv(seed, rows)}")
        all_rows.extend(rows)
        od.extend(o)
        bio.extend(b)
        tox.extend(t)

    # -- Summary ----------------------------------------------------------------
    summary = []
    for metric in EPISODE_METRICS:
        seed_means = [np.mean([r[metric] for r in all_rows if r["train_seed"] == s])
                      for s in SEEDS]
        summary.append({
            "metric": metric,
            "mean_of_seed_means": round(float(np.mean(seed_means)), 4),
            "sd_of_seed_means_ddof0": round(float(np.std(seed_means)), 4),
            **{f"seed_{s}": round(float(m), 4) for s, m in zip(SEEDS, seed_means)},
        })
    ext = {s: sum(r["extinct"] for r in all_rows if r["train_seed"] == s) for s in SEEDS}
    summary.append({"metric": "extinctions_out_of_60",
                    "mean_of_seed_means": sum(ext.values()),
                    "sd_of_seed_means_ddof0": "",
                    **{f"seed_{s}": ext[s] for s in SEEDS}})

    total_steps = sum(r["steps"] for r in all_rows)
    freqs = []
    for a in range(N_ACTIONS):
        n = sum(r[f"action_{a}_count"] for r in all_rows)
        pct = 100.0 * n / total_steps
        freqs.append((a, pct))
        per_seed = {}
        for s in SEEDS:
            srows = [r for r in all_rows if r["train_seed"] == s]
            per_seed[f"seed_{s}"] = round(100.0 * sum(r[f"action_{a}_count"] for r in srows)
                                          / sum(r["steps"] for r in srows), 2)
        summary.append({"metric": f"action_{a}_pct ({ACTION_NAMES[a]})",
                        "mean_of_seed_means": round(pct, 2),
                        "sd_of_seed_means_ddof0": "", **per_seed})

    corr = float(np.corrcoef(od, bio)[0, 1])
    toxin_share = float(np.mean(tox) / np.mean(od))
    summary.append({"metric": "corr_od_vs_total_biomass_per_step_pooled",
                    "mean_of_seed_means": round(corr, 4), "sd_of_seed_means_ddof0": ""})
    summary.append({"metric": "toxin_share_of_mean_od (mean 0.2*toxin / mean od)",
                    "mean_of_seed_means": round(toxin_share, 4), "sd_of_seed_means_ddof0": ""})
    summary.append({"metric": "mean_od_pooled",
                    "mean_of_seed_means": round(float(np.mean(od)), 4),
                    "sd_of_seed_means_ddof0": ""})
    summary.append({"metric": "pooled_steps",
                    "mean_of_seed_means": total_steps, "sd_of_seed_means_ddof0": ""})

    # -- Write -------------------------------------------------------------------
    fields = ["metric", "mean_of_seed_means", "sd_of_seed_means_ddof0"] + \
             [f"seed_{s}" for s in SEEDS]
    with open(PHASE2_DIR / "turbidity_od_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in summary:
            w.writerow({k: row.get(k, "") for k in fields})
    with open(PHASE2_DIR / "turbidity_od_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # -- Print -------------------------------------------------------------------
    print(f"\n{'metric':<22}{'mean':>12}{'SD':>10}   per-seed means")
    for row in summary[:len(EPISODE_METRICS)]:
        seeds = "  ".join(f"{row[f'seed_{s}']:.4f}" for s in SEEDS)
        print(f"{row['metric']:<22}{row['mean_of_seed_means']:>12.4f}"
              f"{row['sd_of_seed_means_ddof0']:>10.4f}   {seeds}")
    print(f"{'extinctions':<22}{sum(ext.values()):>9} / 60   {ext}")
    print("\nAction frequencies (% of steps):")
    for a, pct in freqs:
        print(f"  {a:>2} {ACTION_NAMES[a]:<18}{pct:6.2f}")
    print(f"\nPer-step corr(od, total biomass), {total_steps} steps: {corr:.4f}")
    print(f"Toxin share of mean OD: {toxin_share:.4f}  (mean od {np.mean(od):.4f})")
    print(f"\nWrote {PHASE2_DIR / 'turbidity_od_summary.csv'}")
    print(f"Wrote {PHASE2_DIR / 'turbidity_od_episodes.csv'}")


if __name__ == "__main__":
    main()
