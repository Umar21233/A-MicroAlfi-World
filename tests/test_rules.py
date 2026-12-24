"""
test_rules.py -- Rule-level unit tests for AlphaeWorldEnvV2.

Each test isolates ONE rule by switching the other CA rules off via
world_config, writing the env state directly (biomass, cell_type, age,
local_toxin, global_state) and calling the internal step logic
(_ca_step, _global_dynamics, _compute_reward, _read_od, _bell_curve_arr).
Expected values are computed by hand from the constants documented in
envs/alphae_world_env_v2.py.

Fast: the whole file runs in well under 30 s.

Run with:
    python -m pytest tests/test_rules.py -q
"""

import math
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pytest

import envs.alphae_world_env_v2 as E
from envs.alphae_world_env_v2 import AlphaeWorldEnvV2, TYPE_A, TYPE_B
from agents.random_agent_v2 import WORLD_PRESETS
from agents.fixed_setpoint_agent_v2 import fixed_setpoint_policy_v2

ALL_OFF = {"spreading": False, "mutation": False, "toxin": False,
           "colony_support": False, "photoinhibition": False}

# Global conditions at the centre of every favourable range, so every
# raised-cosine multiplier sits at its peak.
OPTIMAL = dict(light=0.65, temp=0.5, co2=0.525, nutrients=1.0, ph=0.60,
               toxin=0.0, radiation=0.0, humidity=0.55)

# Peak product of the four raised-cosine multipliers (light, CO2, pH, humidity)
PEAK_PRODUCT = 1.4 * 1.3 * 1.2 * 1.2
G_A_OPTIMAL = E.BASE_GROWTH_RATE * PEAK_PRODUCT          # Type A, optimal, N=1, R=0

TOL = dict(rel=1e-5, abs=1e-6)                            # float32 state arrays


# -- Helpers --------------------------------------------------------------------

def make_env(rules=None, no_drifts=False, reward_mode="multi_objective", **globals_):
    """Env with only the given CA rules on, an EMPTY grid and set global state."""
    env = AlphaeWorldEnvV2(world_config={**ALL_OFF, **(rules or {})},
                           no_drifts=no_drifts, reward_mode=reward_mode)
    env.reset(seed=0)
    env.biomass[:] = 0.0
    env.cell_age[:] = 0.0
    env.local_toxin[:] = 0.0
    env.cell_type[:] = TYPE_A
    env.pulse_steps_remaining = 0
    g = {**OPTIMAL, **globals_}
    env.global_state = np.array([g["light"], g["temp"], g["co2"], g["nutrients"],
                                 g["ph"], g["toxin"], g["radiation"], g["humidity"]],
                                dtype=np.float32)
    return env


def place(env, i, j, biomass, cell_type=TYPE_A, age=0.0, toxin=0.0):
    env.biomass[i, j] = biomass
    env.cell_type[i, j] = cell_type
    env.cell_age[i, j] = age
    env.local_toxin[i, j] = toxin


class ConstRNG:
    """Stand-in for env.np_random whose random() returns a constant array."""
    def __init__(self, value):
        self.value = value

    def random(self, shape):
        return np.full(shape, self.value)


class ZeroNoiseRNG:
    def normal(self, loc, scale):
        return 0.0


# -- Raised-cosine response -------------------------------------------------------

bell = AlphaeWorldEnvV2._bell_curve_arr


@pytest.mark.parametrize("lo,hi,peak", [(0.55, 0.75, 1.4), (0.40, 0.65, 1.3),
                                        (0.45, 0.75, 1.2), (0.35, 0.75, 1.2)])
def test_raised_cosine_peak_decrease_and_floor(lo, hi, peak):
    mid, w = (lo + hi) / 2, (hi - lo) / 2
    # Peak at the centre
    assert bell(mid, lo, hi, peak) == pytest.approx(peak)
    # Formula m = peak * 0.5 * (1 + cos(pi*d/2w)) inside 2w
    for d in (0.25 * w, 0.5 * w, w, 1.5 * w):
        expected = peak * 0.5 * (1 + math.cos(math.pi * d / (2 * w)))
        assert bell(mid + d, lo, hi, peak) == pytest.approx(expected)
        assert bell(mid - d, lo, hi, peak) == pytest.approx(expected)   # symmetric
    # Strictly decreasing away from the centre (inside 2w)
    ds = np.linspace(0.0, 1.99 * w, 30)
    vals = [bell(mid + d, lo, hi, peak) for d in ds]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    # 0.05 floor beyond 2w on both sides
    for d in (2.001 * w, 2.5 * w, 10 * w):
        assert bell(mid + d, lo, hi, peak) == 0.05
        assert bell(mid - d, lo, hi, peak) == 0.05


def test_raised_cosine_dips_below_floor_just_inside_2w():
    # As implemented (and as written in the paper's Eq. 2), the cosine part
    # reaches ~0 as |x - centre| -> 2w and the 0.05 floor applies only from
    # 2w outward, so the response is discontinuous there: values just inside
    # 2w are LOWER than values outside it. Pinned here, not "fixed".
    lo, hi, peak = 0.55, 0.75, 1.4
    mid, w = 0.65, 0.10
    inside = bell(mid + 1.98 * w, lo, hi, peak)
    outside = bell(mid + 2.02 * w, lo, hi, peak)
    assert outside == 0.05
    assert inside < 0.05


# -- Growth ---------------------------------------------------------------------

def test_dead_cell_does_not_grow():
    env = make_env()
    place(env, 5, 5, 0.05)          # exactly at the alive threshold -> dead
    env._ca_step()
    assert env.biomass.sum() == pytest.approx(0.05)
    assert env.biomass[env.biomass != env.biomass[5, 5]].sum() == 0.0
    assert env.cell_age[5, 5] == 0.0


def test_type_a_growth_matches_equation():
    env = make_env(nutrients=0.64, radiation=0.5)
    place(env, 5, 5, 1.0)
    env._ca_step()
    expected = E.BASE_GROWTH_RATE * PEAK_PRODUCT * math.sqrt(0.64) * (1 - 0.4 * 0.5)
    assert env.biomass[5, 5] - 1.0 == pytest.approx(expected, **TOL)
    assert env.cell_age[5, 5] == 1.0


def test_type_b_grows_at_70_percent_of_type_a():
    env_a = make_env()
    place(env_a, 5, 5, 1.0, TYPE_A)
    env_b = make_env()
    place(env_b, 5, 5, 1.0, TYPE_B)
    env_a._ca_step()
    env_b._ca_step()
    g_a = env_a.biomass[5, 5] - 1.0
    g_b = env_b.biomass[5, 5] - 1.0
    assert g_a == pytest.approx(G_A_OPTIMAL, **TOL)
    assert g_b == pytest.approx(0.7 * g_a, **TOL)


def test_type_b_is_immune_to_radiation():
    env = make_env(radiation=0.8)
    place(env, 5, 5, 1.0, TYPE_B)
    env._ca_step()
    assert env.biomass[5, 5] - 1.0 == pytest.approx(0.7 * G_A_OPTIMAL, **TOL)


def test_growth_halves_when_local_toxin_above_0_7():
    env_lo = make_env(rules={"toxin": True})
    place(env_lo, 5, 5, 1.0, toxin=0.69)
    env_hi = make_env(rules={"toxin": True})
    place(env_hi, 5, 5, 1.0, toxin=0.71)
    env_lo._ca_step()
    env_hi._ca_step()
    g_lo = env_lo.biomass[5, 5] - 1.0
    g_hi = env_hi.biomass[5, 5] - 1.0
    assert g_lo == pytest.approx(G_A_OPTIMAL, **TOL)
    assert g_hi == pytest.approx(0.5 * g_lo, **TOL)


def test_growth_produces_toxin_three_times_faster_for_type_a():
    env_a = make_env(rules={"toxin": True})
    place(env_a, 5, 5, 1.0, TYPE_A)
    env_b = make_env(rules={"toxin": True})
    place(env_b, 5, 5, 1.0, TYPE_B)
    env_a._ca_step()
    env_b._ca_step()
    tox_per_bio_a = env_a.local_toxin[5, 5] / (env_a.biomass[5, 5] - 1.0)
    tox_per_bio_b = env_b.local_toxin[5, 5] / (env_b.biomass[5, 5] - 1.0)
    assert tox_per_bio_a == pytest.approx(E.TOXIN_PRODUCTION_A / E.BASE_GROWTH_RATE, rel=1e-4)
    assert tox_per_bio_a / tox_per_bio_b == pytest.approx(3.0, rel=1e-4)


# -- Photoinhibition --------------------------------------------------------------

def test_photoinhibition_damages_type_a_only():
    env = make_env(rules={"photoinhibition": True}, light=0.9, co2=0.85)
    place(env, 2, 2, 1.0, TYPE_A)
    place(env, 7, 7, 1.0, TYPE_B)
    env._ca_step()
    # Type A: loses exactly 0.04 and does not grow
    assert env.biomass[2, 2] == pytest.approx(1.0 - 0.04, **TOL)
    # Type B: normal (70%) growth at these conditions; light and CO2 are
    # beyond 2w of their ranges, so both multipliers sit at the 0.05 floor.
    g_b = E.BASE_GROWTH_RATE * 0.7 * 0.05 * 0.05 * 1.2 * 1.2
    assert env.biomass[7, 7] - 1.0 == pytest.approx(g_b, **TOL)


def test_photoinhibition_adds_local_toxin_when_toxin_rule_on():
    env = make_env(rules={"photoinhibition": True, "toxin": True}, light=0.9, co2=0.85)
    place(env, 2, 2, 1.0, TYPE_A, toxin=0.1)
    env._ca_step()
    assert env.local_toxin[2, 2] == pytest.approx(0.1 + 0.005, **TOL)
    assert env.biomass[2, 2] == pytest.approx(0.96, **TOL)


# (Values just below the thresholds: the state is float32, and float32(0.85)
# and float32(0.80) are slightly ABOVE 0.85 and 0.80, so they would trigger.)
@pytest.mark.parametrize("light,co2", [(0.84, 0.9), (0.9, 0.79), (0.8, 0.9)])
def test_photoinhibition_needs_both_thresholds_exceeded(light, co2):
    env = make_env(rules={"photoinhibition": True}, light=light, co2=co2)
    place(env, 2, 2, 1.0, TYPE_A)
    env._ca_step()
    assert env.biomass[2, 2] > 1.0     # grows instead of being damaged


# -- Toxin death ------------------------------------------------------------------

def test_toxin_death_loses_0_03_per_step_and_skips_growth():
    env = make_env(rules={"toxin": True})
    place(env, 5, 5, 1.0, toxin=0.95)
    env._ca_step()
    assert env.biomass[5, 5] == pytest.approx(0.97, **TOL)
    assert env.cell_age[5, 5] == 0.0                     # no growth, no ageing
    assert env.local_toxin[5, 5] == pytest.approx(0.95, **TOL)
    env._ca_step()
    assert env.biomass[5, 5] == pytest.approx(0.94, **TOL)


def test_toxin_at_exactly_0_9_does_not_kill():
    env = make_env(rules={"toxin": True})
    place(env, 5, 5, 1.0, toxin=0.9)
    env._ca_step()
    assert env.biomass[5, 5] > 1.0


# -- Spreading --------------------------------------------------------------------

SPREAD_ORDER = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


@pytest.mark.parametrize("humidity,pulse", [(0.5, False), (0.2, False), (0.5, True)])
def test_spreading_transfers_s_over_8_to_each_empty_neighbour(humidity, pulse):
    # nutrients=0 makes growth exactly zero, isolating the spreading rule
    env = make_env(rules={"spreading": True}, nutrients=0.0, humidity=humidity)
    place(env, 5, 5, 1.0)
    if pulse:
        env.pulse_steps_remaining = 3
    env._ca_step()

    s = 0.08 * (1 + 0.5 * humidity) * (3.0 if pulse else 1.0)
    f = s / 8
    # The first neighbour in the loop order receives exactly s/8 of the donor.
    assert env.biomass[4, 5] == pytest.approx(f, **TOL)
    # The implementation applies the 8 directions one after another, each
    # taking s/8 of the donor's REMAINING biomass (see report notes).
    remaining = 1.0
    for di, dj in SPREAD_ORDER:
        assert env.biomass[5 + di, 5 + dj] == pytest.approx(remaining * f, **TOL)
        remaining -= remaining * f
    assert env.biomass[5, 5] == pytest.approx((1 - f) ** 8, **TOL)
    assert env.biomass.sum() == pytest.approx(1.0, **TOL)      # mass conserved
    if pulse:
        assert env.pulse_steps_remaining == 2


def test_no_spreading_below_0_10_or_into_occupied_cells():
    env = make_env(rules={"spreading": True}, nutrients=0.0)
    place(env, 2, 2, 0.09)          # alive but not > 0.10 -> no spreading
    env._ca_step()
    assert env.biomass.sum() == pytest.approx(0.09, **TOL)
    assert env.biomass[2, 2] == pytest.approx(0.09, **TOL)

    env = make_env(rules={"spreading": True}, nutrients=0.0)
    place(env, 5, 5, 1.0)
    for di, dj in SPREAD_ORDER:     # all neighbours alive -> nothing to spread into
        place(env, 5 + di, 5 + dj, 0.06)
    before = env.biomass.copy()
    env._ca_step()
    assert env.biomass[5, 5] == pytest.approx(1.0, **TOL)
    np.testing.assert_allclose(env.biomass[4:7, 4:7], before[4:7, 4:7], rtol=0, atol=1e-6)


def test_spreading_wraps_around_grid_edges():
    env = make_env(rules={"spreading": True}, nutrients=0.0)
    place(env, 0, 0, 1.0)
    env._ca_step()
    f = 0.08 * (1 + 0.5 * 0.55) / 8
    assert env.biomass[9, 0] == pytest.approx(f, **TOL)       # (-1, 0) wraps to row 9


def test_spreading_on_in_every_preset_and_inert_when_off():
    assert all(WORLD_PRESETS[p]["spreading"] for p in ("easy", "medium", "hard"))
    env = make_env(nutrients=0.0)
    place(env, 5, 5, 1.0)
    env._ca_step()
    assert env.biomass.sum() == pytest.approx(1.0, **TOL)
    assert np.count_nonzero(env.biomass) == 1


# -- Colony support ---------------------------------------------------------------

@pytest.mark.parametrize("n_neighbours,multiplier",
                         [(0, 0.5), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.2), (8, 1.2)])
def test_colony_support_multiplier(n_neighbours, multiplier):
    env = make_env(rules={"colony_support": True})
    place(env, 5, 5, 1.0)
    for di, dj in SPREAD_ORDER[:n_neighbours]:
        place(env, 5 + di, 5 + dj, 0.5)
    env._ca_step()
    assert env.biomass[5, 5] - 1.0 == pytest.approx(multiplier * G_A_OPTIMAL, **TOL)


def test_colony_support_counts_neighbours_across_edges():
    env = make_env(rules={"colony_support": True})
    place(env, 0, 0, 1.0)
    for i, j in [(9, 9), (9, 0), (9, 1), (0, 9)]:   # all neighbours only via wrap-around
        place(env, i, j, 0.5)
    env._ca_step()
    assert env.biomass[0, 0] - 1.0 == pytest.approx(1.2 * G_A_OPTIMAL, **TOL)


# -- Mutation ---------------------------------------------------------------------

def _mutation_pair(rng_value, age=60.0, biomass=1.0, rules=None):
    rules = rules or {}
    envs = []
    for mutation in (True, False):
        env = make_env(rules={**rules, "mutation": mutation})
        place(env, 5, 5, biomass, TYPE_A, age=age, toxin=0.2)
        env.np_random = ConstRNG(rng_value)
        envs.append(env)
    for env in envs:
        env._ca_step()
    return envs


def test_mutation_flips_type_in_place():
    on, off = _mutation_pair(rng_value=0.0, rules={"toxin": True})
    assert on.cell_type[5, 5] == TYPE_B
    assert off.cell_type[5, 5] == TYPE_A
    # Everything else identical to the same step without mutation
    np.testing.assert_array_equal(on.biomass, off.biomass)
    np.testing.assert_array_equal(on.cell_age, off.cell_age)
    np.testing.assert_array_equal(on.local_toxin, off.local_toxin)
    assert np.count_nonzero(on.biomass > 0.05) == 1          # no new cell
    assert np.count_nonzero(on.cell_type == TYPE_B) == 1


@pytest.mark.parametrize("rng_value,age,biomass,mutates", [
    (0.049, 50.0, 0.8, True),     # thresholds are inclusive (>= 50, >= 0.8)
    (0.05, 60.0, 1.0, False),     # probability is strict (< 0.05)
    (0.0, 49.0, 1.0, False),      # too young
    (0.0, 60.0, 0.79, False),     # too little biomass
])
def test_mutation_thresholds(rng_value, age, biomass, mutates):
    on, _ = _mutation_pair(rng_value, age=age, biomass=biomass)
    assert (on.cell_type[5, 5] == TYPE_B) == mutates


def test_type_b_does_not_mutate_back():
    env = make_env(rules={"mutation": True})
    place(env, 5, 5, 1.0, TYPE_B, age=60.0)
    env.np_random = ConstRNG(0.0)
    env._ca_step()
    assert env.cell_type[5, 5] == TYPE_B


@pytest.mark.parametrize("preset", ["easy", "medium"])
def test_no_mutation_in_presets_with_mutation_off(preset):
    assert WORLD_PRESETS[preset]["mutation"] is False
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS[preset])
    env.reset(seed=0)
    env.biomass[:] = 2.0
    env.cell_age[:] = 100.0
    env.local_toxin[:] = 0.0
    env.np_random = ConstRNG(0.0)            # would mutate every eligible cell
    for _ in range(5):
        env._ca_step()
    assert not np.any(env.cell_type == TYPE_B)


def test_mutation_on_only_in_hard_preset():
    assert WORLD_PRESETS["hard"]["mutation"] is True


# -- Passive drifts ---------------------------------------------------------------

DRIFT_START = dict(light=0.5, temp=0.6, co2=0.5, nutrients=0.8, ph=0.6,
                   radiation=0.3, humidity=0.7)
IDX = dict(light=0, temp=1, co2=2, nutrients=3, ph=4, radiation=6, humidity=7)


def _drift_env(no_drifts, step_count):
    env = make_env(no_drifts=no_drifts, **DRIFT_START)   # empty grid: no colony effects
    env.step_count = step_count
    return env


def test_drifts_move_in_documented_direction():
    t = 10
    env = _drift_env(no_drifts=False, step_count=t)
    before = env.global_state.copy()
    env._global_dynamics()
    g = env.global_state
    d = g - before
    # Temperature relaxes towards 0.30 at rate 0.005
    assert d[1] == pytest.approx((0.30 - 0.6) * 0.005, abs=1e-6)
    # CO2 outgassing -0.001
    assert d[2] == pytest.approx(-0.001, abs=1e-6)
    # Nutrients degrade at 0.001 + 2e-5 * t
    assert d[3] == pytest.approx(-(0.001 + 2e-5 * t), abs=1e-6)
    # pH acidifies -0.0008
    assert d[4] == pytest.approx(-0.0008, abs=1e-6)
    # Light: day/night cycle, period 100 (rising in the first half-period)
    assert d[0] == pytest.approx(0.10 * math.sin(2 * math.pi * t / 100) * 0.02, abs=1e-6)
    assert d[0] > 0
    # Humidity relaxes towards 0.40 at rate 0.01
    assert d[7] == pytest.approx((0.40 - 0.7) * 0.01, abs=1e-6)


def test_drift_light_falls_in_second_half_and_temperature_rises_from_below():
    env = _drift_env(no_drifts=False, step_count=60)
    env.global_state[1] = 0.1                       # below the 0.30 target
    env.global_state[7] = 0.2                       # below the 0.40 target
    before = env.global_state.copy()
    env._global_dynamics()
    d = env.global_state - before
    assert d[0] < 0
    assert d[1] == pytest.approx((0.30 - 0.1) * 0.005, abs=1e-6)
    assert d[7] == pytest.approx((0.40 - 0.2) * 0.01, abs=1e-6)


def test_no_drifts_freezes_the_six_drifting_variables():
    env = _drift_env(no_drifts=True, step_count=10)
    before = env.global_state.copy()
    for _ in range(20):
        env._global_dynamics()
        env.step_count += 1
    g = env.global_state
    for name in ("light", "temp", "co2", "nutrients", "ph", "humidity"):
        assert g[IDX[name]] == before[IDX[name]], name
    assert g[IDX["radiation"]] != before[IDX["radiation"]]   # radiation noise stays on


def test_no_drifts_keeps_colony_effects():
    env = _drift_env(no_drifts=True, step_count=10)
    env.biomass[:] = 2.0                           # mean biomass 2.0
    before = env.global_state.copy()
    env._global_dynamics()
    d = env.global_state - before
    assert d[2] == pytest.approx(-2.0 * 0.003, abs=1e-6)               # CO2 drawdown
    assert d[3] == pytest.approx(-2.0 * E.NUTRIENT_UPTAKE * 0.1, abs=1e-6)
    assert d[4] == pytest.approx(-2.0 * E.PH_ACIDIFICATION * 0.1, abs=1e-6)
    for name in ("light", "temp", "humidity"):
        assert d[IDX[name]] == 0.0, name


def test_radiation_noise_bounded_and_global_toxin_recomputed():
    env = _drift_env(no_drifts=True, step_count=0)
    env.local_toxin[:] = 0.3
    for _ in range(50):
        prev = float(env.global_state[6])
        env._global_dynamics()
        assert abs(float(env.global_state[6]) - prev) <= 0.05 + 1e-6
        assert env.global_state[5] == pytest.approx(0.3 - 0.005, abs=1e-6)


# -- Reward modes -----------------------------------------------------------------

# A constructed step: biomass_delta, coverage, toxin, pH, action cost
BD, COV, TOX, PH, COST = 2.5, 0.6, 0.1, 0.5, 0.06
PH_PEN = abs(PH - 0.6) * 0.5


@pytest.mark.parametrize("mode,expected", [
    ("multi_objective", 10 * BD + 2 * COV - COST - 3 * TOX - PH_PEN),
    ("biomass_only",    10 * BD - COST),
    ("turbidity",       10 * COV - 0.5 * COST),
    ("turbidity_delta", 10 * (COV - 0.45) - 0.5 * COST),
    ("efficiency",      0.1 * 120.0 / 1.5),
    ("sustainability",  10 * BD + 2 * COV - COST - 6 * TOX - PH_PEN - (1 - COV)),
    ("turbidity_od",    10 * 0.35 - 0.5 * COST),
])
def test_reward_mode_hand_computed(mode, expected):
    env = make_env(reward_mode=mode)
    env.biomass[:] = 1.2                  # total biomass 120
    env.total_action_cost = 1.5
    env.prev_coverage = 0.45
    env.last_od = 0.35
    assert env._compute_reward(BD, COV, TOX, PH_PEN, COST) == pytest.approx(expected, **TOL)


def test_efficiency_reward_before_any_cost():
    env = make_env(reward_mode="efficiency")
    env.total_action_cost = 0.0
    assert env._compute_reward(BD, COV, TOX, PH_PEN, 0.0) == pytest.approx(10 * BD)


def test_unknown_reward_mode_raises():
    env = make_env(reward_mode="nonsense")
    with pytest.raises(ValueError, match="turbidity_od"):
        env._compute_reward(BD, COV, TOX, PH_PEN, COST)


def test_turbidity_delta_first_step_equals_turbidity():
    a = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"], reward_mode="turbidity")
    b = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"], reward_mode="turbidity_delta")
    a.reset(seed=3)
    b.reset(seed=3)
    _, ra, *_ = a.step(0)
    _, rb, *_ = b.step(0)
    assert ra == pytest.approx(rb)


# -- turbidity_od -----------------------------------------------------------------

def _rollout(reward_mode, seed, actions, world="hard"):
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS[world], reward_mode=reward_mode)
    obs, _ = env.reset(seed=seed)
    biomass, coverage, observations, ods = [], [], [obs], []
    for a in actions:
        obs, r, term, trunc, info = env.step(a)
        biomass.append(env.biomass.copy())
        coverage.append(info["colony_coverage"])
        observations.append(obs)
        ods.append(info["od"])
        if term or trunc:
            break
    return biomass, coverage, observations, ods


def test_turbidity_od_trajectory_identical_to_multi_objective():
    rng = np.random.default_rng(1)
    actions = [int(a) for a in rng.integers(0, 11, size=200)]
    b1, c1, o1, _ = _rollout("multi_objective", 17, actions)
    b2, c2, o2, _ = _rollout("turbidity_od", 17, actions)
    assert len(b1) == len(b2)
    for x, y in zip(b1, b2):
        np.testing.assert_array_equal(x, y)
    assert c1 == c2
    for x, y in zip(o1, o2):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("mode", ["multi_objective", "biomass_only", "turbidity",
                                  "turbidity_delta", "efficiency", "sustainability",
                                  "turbidity_od"])
def test_od_reported_for_every_mode_and_quantised(mode):
    rng = np.random.default_rng(2)
    actions = [int(a) for a in rng.integers(0, 11, size=60)]
    *_, ods = _rollout(mode, 5, actions)
    assert len(ods) > 0
    for od in ods:
        assert od >= 0.0
        q = od / 0.05
        assert abs(q - round(q)) < 1e-9, od


def test_od_sequence_same_for_every_mode_and_reproducible():
    actions = [10, 5, 7, 0] * 25
    *_, od1 = _rollout("multi_objective", 8, actions)
    *_, od2 = _rollout("turbidity_od", 8, actions)
    *_, od3 = _rollout("turbidity_od", 8, actions)
    assert od1 == od2 == od3


def test_od_noise_free_value_and_reward():
    env = make_env(reward_mode="turbidity_od")
    env._od_rng = ZeroNoiseRNG()
    od = env._read_od(total_biomass=212.0, toxin_level=0.13)
    expected = round((212.0 / 500 + 0.2 * 0.13) / 0.05) * 0.05      # 0.45
    assert od == pytest.approx(expected)
    assert od == pytest.approx(0.45)
    assert env._read_od(total_biomass=0.0, toxin_level=0.0) == 0.0
    env.last_od = od
    assert env._compute_reward(0.0, 0.0, 0.0, 0.0, 0.08) == pytest.approx(10 * 0.45 - 0.04)


def test_od_generator_is_separate_and_seeded_with_offset():
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"], reward_mode="turbidity_od")
    env.reset(seed=42)
    ref = np.random.default_rng(42 + 10_000)
    assert env._od_rng.normal(0.0, 0.2) == ref.normal(0.0, 0.2)
    assert env._od_rng is not env.np_random


def test_od_correlates_with_biomass():
    # NOTE: a uniformly random policy never grows the colony (total biomass
    # stays around 4 of 500), so the biomass signal is far below the 0.2 OD
    # noise and the correlation is ~0. The fixed setpoint controller spans
    # the full biomass range, which is what this test needs.
    env = AlphaeWorldEnvV2(world_config=WORLD_PRESETS["hard"], reward_mode="turbidity_od")
    biomass, ods = [], []
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(fixed_setpoint_policy_v2(obs))
            biomass.append(info["total_biomass"])
            ods.append(info["od"])
            done = term or trunc
    assert len(biomass) >= 300
    assert np.corrcoef(biomass, ods)[0, 1] > 0.8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
