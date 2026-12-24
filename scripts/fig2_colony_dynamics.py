"""
fig2_colony_dynamics.py -- Paper Fig. 2: colony dynamics before and during a
controller fault.

Hard world with drifts, evaluation seeds 114 and 111. Steps are counted from
0 at reset; step k is the state after the k-th action. The fixed setpoint
controller chooses the actions for steps 1-60. From step 61 a fault replaces
it: the action is 1 (increase light) when the step counter at the moment of
choosing is even and 3 (increase CO2) when it is odd -- the counter is 60
when the first fault action is chosen, so the fault starts with action 1.
This drives light and CO2 into the photoinhibition region.

    (a) 10x10 biomass grids of seed 114 at steps 0, 30, 60, 80, 130 and 200
        (white-to-green colour map, square-root scale 0-5, rings mark living
        Type B cells)
    (b) total biomass per step, both seeds
    (c) colony coverage per step, both seeds, dotted line at the 0.05
        extinction threshold
    In (b) and (c) the fault period is shaded and a cross marks an episode
    that ends early.

Output: figures/paper/Fig2_colony_dynamics.png (600 dpi)

Usage (from project root):
    python scripts/fig2_colony_dynamics.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402
import numpy as np  # noqa: E402

from envs.alphae_world_env_v2 import AlphaeWorldEnvV2, TYPE_B, EXTINCTION_COVERAGE  # noqa: E402
from agents.random_agent_v2 import WORLD_PRESETS  # noqa: E402
from agents.fixed_setpoint_agent_v2 import fixed_setpoint_policy_v2  # noqa: E402

SEEDS = (114, 111)
GRID_SEED = 114
GRID_STEPS = (0, 30, 60, 80, 130, 200)
FAULT_START = 61          # first step whose action comes from the fault
MAX_STEPS = 200
OUT_PATH = PROJECT_ROOT / "figures" / "paper" / "Fig2_colony_dynamics.png"

CMAP = LinearSegmentedColormap.from_list("white_green", ["#ffffff", "#c7e9c0", "#41ab5d", "#00441b"])
NORM = PowerNorm(gamma=0.5, vmin=0.0, vmax=5.0)
SEED_COLOURS = {114: "#1b7837", 111: "#b2182b"}


def action_for(counter, obs):
    """Action chosen when env.step_count == counter (0 at reset).

    It produces state counter + 1, so the fixed setpoint controller covers
    steps 1-60 (counter 0-59) and the fault covers steps 61-200.
    """
    if counter < FAULT_START - 1:
        return fixed_setpoint_policy_v2(obs)
    return 1 if counter % 2 == 0 else 3


def simulate(seed):
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"], max_steps=MAX_STEPS)
    obs, _ = env.reset(seed=seed)
    biomass = [float(env.biomass.sum())]
    coverage = [float(np.mean(env.biomass > 0.05))]
    grids = {0: (env.biomass.copy(), env.cell_type.copy())}
    terminated = False
    while True:
        obs, _, terminated, truncated, info = env.step(action_for(env.step_count, obs))
        biomass.append(float(env.biomass.sum()))
        coverage.append(float(np.mean(env.biomass > 0.05)))
        if env.step_count in GRID_STEPS:
            grids[env.step_count] = (env.biomass.copy(), env.cell_type.copy())
        if terminated or truncated:
            break
    return {"biomass": np.array(biomass), "coverage": np.array(coverage),
            "grids": grids, "extinct": terminated, "last_step": env.step_count}


def plot(runs):
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig = plt.figure(figsize=(7.2, 4.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.5], hspace=0.32)
    top = outer[0].subgridspec(1, len(GRID_STEPS) + 1, wspace=0.12,
                               width_ratios=[1] * len(GRID_STEPS) + [0.07])
    bottom = outer[1].subgridspec(1, 2, wspace=0.28)

    run = runs[GRID_SEED]
    im = None
    for i, step in enumerate(GRID_STEPS):
        ax = fig.add_subplot(top[0, i])
        if step in run["grids"]:
            bio, ctype = run["grids"][step]
            im = ax.imshow(bio, cmap=CMAP, norm=NORM, interpolation="nearest")
            rows, cols = np.nonzero((ctype == TYPE_B) & (bio > 0.05))
            ax.scatter(cols, rows, s=9, facecolors="none", edgecolors="#08306b", linewidths=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"step {step}" + (" (fault)" if step >= FAULT_START else ""), fontsize=7)
        if i == 0:
            ax.text(-0.25, 1.25, "(a)", transform=ax.transAxes, fontsize=8, fontweight="bold")
    cax = fig.add_subplot(top[0, -1])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1, 2, 3, 5])
    cb.set_label("cell biomass", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    # match the colour bar height to the (square) grid panels
    fig.canvas.draw()
    grid_box = fig.axes[0].get_position()
    cbox = cax.get_position()
    cax.set_position([cbox.x0, grid_box.y0, cbox.width, grid_box.height])

    ax_b = fig.add_subplot(bottom[0, 0])
    ax_c = fig.add_subplot(bottom[0, 1])
    for ax, key, label, tag in ((ax_b, "biomass", "total biomass", "(b)"),
                                (ax_c, "coverage", "colony coverage", "(c)")):
        ax.axvspan(FAULT_START - 1, MAX_STEPS, color="#bdbdbd", alpha=0.35, lw=0,
                   label="fault (actions 1/3)")
        for seed in SEEDS:
            r = runs[seed]
            y = r[key]
            ax.plot(np.arange(len(y)), y, color=SEED_COLOURS[seed], lw=1.0, label=f"seed {seed}")
            if r["extinct"]:
                ax.plot(r["last_step"], y[-1], marker="x", color=SEED_COLOURS[seed],
                        ms=6, mew=1.2, ls="none")
        ax.set_xlim(0, MAX_STEPS)
        ax.set_xlabel("step")
        ax.set_ylabel(label)
        ax.text(-0.14, 1.04, tag, transform=ax.transAxes, fontsize=8, fontweight="bold")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ext_line = ax_c.axhline(EXTINCTION_COVERAGE, color="k", ls=":", lw=0.8,
                            label="extinction threshold (0.05)")
    ax_c.set_ylim(0, 1.05)
    ax_b.set_ylim(bottom=0)
    handles, _ = ax_b.get_legend_handles_labels()
    cross = plt.Line2D([], [], marker="x", color="#555555", ls="none", ms=5, mew=1.1,
                       label="episode ends (extinction)")
    ax_c.legend(handles=handles + [cross, ext_line], frameon=False, fontsize=6,
                loc="lower right", bbox_to_anchor=(1.0, 0.08))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    runs = {seed: simulate(seed) for seed in SEEDS}
    plot(runs)

    r114, r111 = runs[114], runs[111]
    peak_step = int(np.argmax(r114["biomass"]))
    print(f"seed 114 peak biomass: {r114['biomass'][peak_step]:.1f} at step {peak_step}")
    print(f"seed 114 final biomass (step {r114['last_step']}): {r114['biomass'][-1]:.1f}"
          f"{'  [extinct]' if r114['extinct'] else ''}")
    if r111["extinct"]:
        print(f"seed 111 goes extinct at step {r111['last_step']}")
    else:
        print(f"seed 111 does not go extinct (final biomass {r111['biomass'][-1]:.1f})")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
