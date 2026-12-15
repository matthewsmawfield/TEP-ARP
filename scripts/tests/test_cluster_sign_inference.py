"""Regression tests for cluster-robust companion-redshift inference (Step 37 & Step 25)."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "outputs"


def _cluster_sign_sandwich(group_ids, dv):
    """Reference whole-group sandwich estimator for sign fraction f_+."""
    dv = np.asarray(dv, dtype=float)
    mask = (dv > 0) | (dv < 0)
    gids = np.asarray(group_ids)[mask]
    y = (dv[mask] > 0).astype(float)
    n = len(y)
    f = float(y.mean())
    uniq, inv = np.unique(gids, return_inverse=True)
    sizes = np.bincount(inv).astype(float)
    pos = np.bincount(inv, weights=y)
    u = pos - f * sizes
    se = float(np.sqrt(np.sum(u * u)) / n)
    deff = float((se / np.sqrt(0.25 / n)) ** 2)
    return f, se, deff, len(uniq)


def test_cluster_sandwich_inflates_se_for_correlated_groups():
    """Groups of m perfectly correlated satellites have design effect m."""
    m = 5
    n_groups = 1000
    rng = np.random.default_rng(42)
    g_sign = rng.choice([-1.0, 1.0], size=n_groups)
    gids = np.repeat(np.arange(n_groups), m)
    dv = np.repeat(g_sign * 50.0, m)

    _, se, deff, g = _cluster_sign_sandwich(gids, dv)
    assert g == n_groups
    # Under perfect within-group correlation, Var(f) = f(1-f)/G = m * f(1-f)/N
    assert deff == pytest.approx(m, rel=0.05)
    assert se > np.sqrt(0.25 / len(dv)) * 2.0


def test_step37_sdss_cluster_inference_invariants():
    """Verify regenerated Step 37 JSON uses cluster-robust inference everywhere."""
    s37 = json.loads((RESULTS / "step_37_sdss_companion_asymmetry.json").read_text())
    bound = s37["offset_statistics"][1]

    assert bound["n_satellites"] == 162650
    assert bound["n_groups"] == 82959
    assert bound["frac_positive"] == pytest.approx(82540 / 162650, abs=1e-9)
    assert bound["design_effect"] == pytest.approx(1.2955, rel=1e-2)
    assert bound["frac_positive_cluster_se"] > np.sqrt(0.25 / 162650)
    assert bound["cluster_p_vs_half"] == pytest.approx(1.198e-7, rel=0.05)
    assert bound["cluster_p_vs_half"] > bound["binomial_p_vs_half_independent_naive"] * 50.0

    # Whole-group bootstrap CI must be wider than naive row-wise CI
    lo_g, hi_g = bound["frac_positive_ci95_group_bootstrap"]
    lo_n, hi_n = bound["frac_positive_ci95_rowwise_naive"]
    assert (hi_g - lo_g) > (hi_n - lo_n)
    assert lo_g > 0.5

    # Separate bound group counts: 82,960 with bound rows vs 82,959 non-tie
    pg = s37["per_group_bound"]
    assert pg["n_groups_with_bound_rows"] == 82960
    assert pg["n_groups_nonzero_sign"] == 82959

    # Bound-population richness split present alongside all-offsets
    rb = s37["richness_split_bound"]
    assert len(rb) == 3
    assert rb[2]["frac_positive"] == pytest.approx(0.5113, abs=5e-4)
    assert rb[2]["cluster_p_vs_half"] < 0.01

    # Cluster-robust contrast trend & spatial-block diagnostics present
    ct = s37["contrast_trend_cluster_robust"]
    assert ct["sign_slope_per_mag"] > 0.003
    assert ct["sign_slope_p"] < 0.01
    assert ct["dv_slope_kms_per_mag"] > 1.5
    assert ct["dv_slope_p"] < 0.01

    sb = s37["spatial_block_sensitivity"]
    assert "block_10deg" in sb and "block_20deg" in sb
    assert sb["block_10deg"]["block_p_vs_half"] < 1e-6


def test_step25_tully_symmetric_cluster_inference():
    """Verify Step 25 (Tully 2015) uses the same cluster-robust SE helper."""
    s25 = json.loads((RESULTS / "step_25_satellite_redshift_asymmetry.json").read_text())
    row = s25["offset_statistics"][0]
    assert row["n_groups"] == 2822
    assert row["frac_positive_cluster_se"] == pytest.approx(0.00856, rel=0.05)
    assert row["cluster_p_two_sided"] > 0.5
