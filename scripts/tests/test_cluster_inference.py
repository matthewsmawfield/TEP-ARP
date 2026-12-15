#!/usr/bin/env python3
"""Regression test for issues.md #64 cluster-robust sign inference.

Builds a synthetic clustered sign dataset in which independent-row
inference is anti-conservative by construction, and checks that the
whole-group sandwich recovers the expected inflated variance while
the naive independent-row standard error understates it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def _synthetic_clustered():
    """60 groups; each group has a shared sign bias (ICC by design).

    Group i draws a latent probability p_i in {0.2, 0.8} (heavy
    concordance), then each member sign is Bernoulli(p_i). The
    marginal positive fraction is 0.5, so the null holds; the
    row-wise SE sqrt(0.25/n) is far too small against the true
    Monte-Carlo scatter of the group-level estimator.
    """
    rng = np.random.default_rng(7)
    frames = []
    for g in range(60):
        p_i = rng.choice([0.2, 0.8])
        size = rng.integers(1, 8)
        signs = rng.random(size) < p_i
        frames.append(pd.DataFrame({
            "GroupID": g,
            "dv_kms": np.where(signs, 1.0, -1.0),
        }))
    return pd.concat(frames, ignore_index=True)


def _cluster_se(d):
    """Same sandwich as step_37._cluster_sign_inference."""
    d = d[(d["dv_kms"] > 0) | (d["dv_kms"] < 0)].copy()
    d["y"] = (d["dv_kms"] > 0).astype(np.int8)
    n = len(d)
    grp = d.groupby("GroupID", sort=False)["y"].agg(["size", "sum"])
    sizes = grp["size"].to_numpy(dtype=float)
    pos = grp["sum"].to_numpy(dtype=float)
    f = float(pos.sum() / n)
    u = pos - f * sizes
    se = float(np.sqrt(np.sum(u * u)) / n)
    return f, se, n


def test_cluster_sandwich_recovers_inflated_variance():
    df = _synthetic_clustered()
    f, se_cl, n = _cluster_se(df)
    se_naive = np.sqrt(0.25 / n)
    # Clustered design: the sandwich SE must exceed the naive SE by a
    # large margin (the synthetic ICC makes row-wise inference
    # anti-conservative by construction).
    assert se_cl > 1.3 * se_naive, (
        f"sandwich {se_cl:.5f} should exceed 1.3x naive {se_naive:.5f}")
    # Naive inference would report a spurious z; cluster inference
    # must not reject the symmetric null at extreme significance.
    z_naive = abs(f - 0.5) / se_naive
    z_cl = abs(f - 0.5) / se_cl
    assert z_cl < z_naive
    assert z_cl < 3.0, f"cluster z {z_cl:.2f} should stay mild"
    assert norm.sf(abs(z_cl)) * 2 > 1e-3


def test_cluster_se_scales_like_group_count():
    """Independent groups (one member each): sandwich == naive."""
    rng = np.random.default_rng(11)
    n = 500
    df = pd.DataFrame({
        "GroupID": np.arange(n),
        "dv_kms": np.where(rng.random(n) < 0.5, 1.0, -1.0),
    })
    f, se_cl, n2 = _cluster_se(df)
    se_naive = np.sqrt(0.25 / n2)
    assert abs(se_cl - se_naive) / se_naive < 0.15, (
        f"one-member groups: sandwich {se_cl:.5f} should approximate "
        f"naive {se_naive:.5f}")


def test_step37_output_uses_cluster_fields():
    """The regenerated step 37 JSON must carry cluster-robust fields
    and must not expose the naive binomial under the old key."""
    import json
    out = PROJECT_ROOT / "results" / "outputs" / \
        "step_37_sdss_companion_asymmetry.json"
    if not out.exists():
        pytest.skip("step 37 output not generated")
    d = json.loads(out.read_text())
    bound = d["offset_statistics"][1]
    assert "cluster_p_vs_half" in bound
    assert "binomial_p_vs_half" not in bound
    assert "binomial_p_vs_half_independent_naive" in bound
    assert bound["design_effect"] > 1.0
    assert bound["effective_n_independent"] < bound["n_satellites"]
    assert 0.0 < bound["cluster_p_vs_half"] < 1e-4
    assert bound["n_groups"] == 82959
    # two exact-zero rows: groups with bound rows must be 82,960
    assert d["per_group_bound"]["n_groups_with_bound_rows"] == 82960
    assert d["per_group_bound"]["n_groups_nonzero_sign"] == 82959
