"""Tests for the uplift math used in the notebook.

Mock portfolio project: Incremental Ad Targeting (ML-Driven).
The functions below mirror the notebook implementations exactly, so the
hand-checkable examples here also validate the notebook formulas.
"""
import math

import duckdb
import numpy as np
import pandas as pd
import pytest


FEATURES = [f"f{i}" for i in range(12)]
FORBIDDEN_FEATURES = {"treatment", "exposure", "visit", "conversion"}


def qini_curve_manual(y_true, score, treatment):
    """Qini curve: Q(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k), ranked by score."""
    order = np.argsort(np.asarray(score), kind="mergesort")[::-1]
    y = np.asarray(y_true, dtype=float)[order]
    t = np.asarray(treatment, dtype=float)[order]
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(n_c > 0, n_t / np.where(n_c == 0, 1, n_c), 0.0)
    q = y_t - y_c * ratio
    return np.r_[0, np.arange(1, len(y) + 1)], np.r_[0.0, q]


def lift_ci(n_t, y_t, n_c, y_c, z=1.959964):
    """Two-proportion difference, Wald 95% CI (same formula as notebook)."""
    p_t, p_c = y_t / n_t, y_c / n_c
    diff = p_t - p_c
    se = math.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    return diff, diff - z * se, diff + z * se


def test_qini_hand_example():
    # 4 users ranked by score: treated-visit, control-visit,
    # treated-no-visit, control-no-visit.
    y = [1, 1, 0, 0]
    t = [1, 0, 1, 0]
    score = [0.9, 0.8, 0.2, 0.1]
    x, q = qini_curve_manual(y, score, t)
    # k=1: Yt=1, Yc=0            -> Q = 1
    # k=2: Yt=1, Yc=1, Nt/Nc=1   -> Q = 0
    # k=3: Yt=1, Yc=1, Nt/Nc=2   -> Q = -1
    # k=4: Yt=1, Yc=1, Nt/Nc=1   -> Q = 0
    assert x.tolist() == [0, 1, 2, 3, 4]
    assert q.tolist() == pytest.approx([0.0, 1.0, 0.0, -1.0, 0.0])


def test_qini_matches_scikit_uplift():
    from sklift.metrics import qini_curve

    rng = np.random.default_rng(3)
    n = 500
    score = rng.random(n)
    treatment = (rng.random(n) < 0.85).astype(int)
    y = (rng.random(n) < 0.04 + 0.02 * treatment).astype(int)
    x_skl, q_skl = qini_curve(y, score, treatment)
    x_man, q_man = qini_curve_manual(y, score, treatment)
    # scikit-uplift only keeps distinct-score thresholds; with continuous
    # scores every point is kept, so the curves must agree exactly.
    assert len(x_skl) == len(x_man)
    assert np.allclose(q_skl, q_man)


def test_lift_ci_hand_example():
    # Treated 50/1000 visits vs control 30/1000: diff = 0.02 exactly.
    diff, lo, hi = lift_ci(1000, 50, 1000, 30)
    assert diff == pytest.approx(0.02)
    se = math.sqrt(0.05 * 0.95 / 1000 + 0.03 * 0.97 / 1000)
    assert lo == pytest.approx(0.02 - 1.959964 * se)
    assert hi == pytest.approx(0.02 + 1.959964 * se)
    assert lo < diff < hi


def test_no_leakage_feature_list():
    assert FEATURES == [f"f{i}" for i in range(12)]
    assert not (set(FEATURES) & FORBIDDEN_FEATURES)


def test_sql_pandas_parity_fixture():
    df = pd.DataFrame(
        {
            "treatment": [0, 0, 0, 1, 1, 1, 1],
            "exposure": [0, 0, 0, 1, 0, 1, 0],
            "visit": [1, 0, 0, 1, 1, 0, 0],
            "conversion": [0, 0, 0, 1, 0, 0, 0],
        }
    )
    con = duckdb.connect()
    con.register("criteo_sample", df)
    sql = con.execute(
        """
        SELECT treatment, COUNT(*) AS users,
               AVG(visit) AS visit_rate, AVG(conversion) AS conversion_rate
        FROM criteo_sample GROUP BY treatment ORDER BY treatment
        """
    ).df()
    pandas_result = (
        df.groupby("treatment")
        .agg(users=("visit", "size"), visit_rate=("visit", "mean"),
             conversion_rate=("conversion", "mean"))
        .reset_index()
    )
    pd.testing.assert_frame_equal(
        sql.reset_index(drop=True), pandas_result, check_dtype=False
    )
