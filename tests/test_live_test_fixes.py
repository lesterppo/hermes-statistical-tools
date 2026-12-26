"""Regression tests for the 2026-12-26 independent live test (Muse + Gemini).

Each test locks one bug found by running a real-world-style RCT analysis
(n=240 synthetic) through all five tools on a fresh clone.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from pspp_tool import pspp_run  # noqa: E402
from medical_ext_tool import medical_ext_run  # noqa: E402


def J(out):
    return json.loads(out)


RCT = "arm,base,sex\n" + "\n".join(
    f"{i % 2},{8.0 + (i % 7) * 0.3},{i % 2}" for i in range(40)) + "\n"
SURV = "T,E,arm\n" + "\n".join(
    f"{5 + (i % 20)},{1 if i % 3 else 0},{i % 2}" for i in range(60)) + "\n"


def test_desc_accepts_string_variable():
    k = J(pspp_run(t="desc", d=RCT, v="base"))["k"]
    assert len(k["vars"]) == 1 and k["vars"][0]["n"] == "base"
    assert k["vars"][0]["N"] == 40


def test_desc_missing_variable_is_error_not_silent_empty():
    assert "e" in J(pspp_run(t="desc", d=RCT, v="nope"))
    assert "e" in J(pspp_run(t="examine", d=RCT, v=["base", "nope"]))


def test_examine_accepts_string_variable():
    k = J(pspp_run(t="examine", d=RCT, v="base"))["k"]
    assert len(k["vars"]) == 1


def test_ttest_sign_consistency():
    # group 1 clearly higher: t, md, d, CI must all be positive (g2-g1)
    d = "arm,val\n0,1\n0,2\n0,4\n1,5\n1,7\n1,8\n"
    k = J(pspp_run(t="ttest", d=d, a="arm", v="val", g=[0, 1]))["k"]
    assert k["md"] > 0 and k["d"] > 0 and k["t"] > 0
    assert k["ci_l"] > 0 and k["dir"] == "g2-g1"
    assert abs(k["t"] - 3.4744) < 1e-3


def test_crosstab_zero_cell_any_position():
    cases = [
        "arm,ae\n0,0\n0,0\n0,1\n1,0\n1,0\n1,0\n",   # zero at (1,1) numerator
        "arm,ae\n0,1\n0,1\n0,1\n1,0\n1,1\n1,1\n",   # zero at (0,0) numerator
        "arm,ae\n0,0\n0,0\n0,0\n1,0\n1,1\n1,1\n",   # zero at (0,1) denominator
        "arm,ae\n0,0\n0,1\n0,1\n1,1\n1,1\n1,1\n",   # zero at (1,0) denominator
    ]
    for d in cases:
        out = J(pspp_run(t="crosstab", d=d, a="arm", v="ae"))
        assert "e" not in out, out
        assert out["k"]["OR"] > 0 and out["k"]["OR_corrected"] is True
        assert out["k"]["OR_ci"][0] > 0


def test_malformed_csv_is_error_not_silent():
    ragged = "a,b,c\n1,2\n3,4,5\n"
    assert "e" in J(pspp_run(t="desc", d=ragged, v="a"))
    unclosed = 'a,b\n1,"unclosed\n2,3\n'
    assert "e" in J(pspp_run(t="desc", d=unclosed, v="a"))
    dup = "a,a\n1,2\n3,4\n"
    assert "e" in J(pspp_run(t="desc", d=dup, v="a"))


def test_small_p_value_not_rounded_to_zero():
    # Mann-Whitney with complete separation: p << 1e-4, must not read 0.0
    rows = "\n".join([f"0,{i}" for i in range(20)] + [f"1,{100 + i}" for i in range(20)])
    k = J(pspp_run(t="mw", d="arm,val\n" + rows + "\n", a="arm", v="val", g=[0, 1]))["k"]
    assert 0 < k["p"] < 1e-4


def test_roc_accepts_o_alias_and_freq_accepts_v_alias():
    d = "resp,score\n" + "\n".join(f"{i % 2},{i}" for i in range(40)) + "\n"
    assert "AUC" in J(pspp_run(t="roc", d=d, o="resp", v="score", pos=1))["k"]
    assert "freq" in J(pspp_run(t="freq", d=RCT, v="sex"))["k"]


def test_logrank_chi2_and_z_labels():
    out = J(medical_ext_run(action="logrank", d=SURV, t="T", e="E", g="arm"))
    assert out["df"] == 1
    assert abs(out["z"] - math.sqrt(out["chi2"])) < 1e-5
    assert out["chi2"] != out["z"] or out["chi2"] in (0, 1)


def test_km_logrank_labels_and_compact_mode():
    full = J(medical_ext_run(action="km", d=SURV, t="T", e="E", g="arm"))
    assert "chi2" in full["logrank"] and "surv" in full["g"]["0"]
    compact = J(medical_ext_run(action="km", d=SURV, t="T", e="E", g="arm",
                                 compact=True))
    assert "surv" not in compact["g"]["0"]
    assert compact["g"]["0"]["median"] == full["g"]["0"]["median"]
    assert len(json.dumps(compact)) < len(json.dumps(full)) / 3


def test_power_ceiling_sample_size():
    out = J(medical_ext_run(action="prop", n=0, p1=0.40, p2=0.55, pw=0.8, a=0.05))
    assert abs(out["nobs1"] - 172.6589) < 1e-3
    assert out["nobs1_ceil"] == 173
    out = J(medical_ext_run(action="ttest", d_es=0.5, n=0, pw=0.8, a=0.05))
    assert out["nobs1_ceil"] == 64
    out = J(medical_ext_run(action="anova", n=0, f=0.3, pw=0.8, a=0.05, k=3))
    assert out["nobs_ceil"] == math.ceil(out["nobs"] - 1e-9)


# ── Round 2: deep test of all 67 actions (2026-12-26) ──────────────
def test_pttest_constant_difference_guard():
    d = "pre,post\n" + "\n".join(f"{i},{i+1}" for i in range(20)) + "\n"
    k = J(pspp_run(t="pttest", d=d, a="pre", v="post"))["k"]
    assert k["t"] is None and k["md"] == -1.0 and "warn" in k


def test_logistic_perfect_separation_warns_not_crashes():
    rows = "\n".join(f"{1 if v > 10 else 0},{v:.2f}"
                     for v in [8 + i * 0.1 for i in range(41)])
    out = J(pspp_run(t="logistic", d="bin,x1\n" + rows + "\n", o="bin", p=["x1"]))
    assert "e" not in out and "warn_separation" in out["k"]


def test_factor_var_pct_of_total_variance():
    import numpy as np
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 100)
    cols = {f"i{j}": np.round(base + rng.normal(0, .5, 100), 3) for j in range(6)}
    d = ",".join(cols) + "\n" + "\n".join(
        ",".join(str(cols[c][i]) for c in cols) for i in range(100)) + "\n"
    k = J(pspp_run(t="factor", d=d, v=list(cols), n=2))["k"]
    assert abs(k["total_var"] - 6.0) < 0.01
    assert abs(k["components"][0]["var_pct"]
               - k["components"][0]["eigenvalue"] / 6 * 100) < 2.0


def test_power_ttest_exact_n():
    k = J(pspp_run(t="power", d=RCT, power_test="ttest", calc="n",
                   es_val=0.5, alpha=0.05))["k"]
    assert k["n1"] == 64 and k["n_total"] == 128


def test_evalue_no_invented_e_lower():
    k = J(pspp_run(t="evalue", d=RCT, or_val=2.5))["k"]
    assert abs(k["E_value"] - 4.4365) < 1e-3 and "E_lower" not in k


def test_zip_recovers_low_zero_inflation():
    import numpy as np
    rng = np.random.default_rng(1)
    x = rng.normal(10, 2, 300)
    cnt = rng.poisson(3, 300)
    d = "cnt,x1\n" + "\n".join(f"{cnt[i]},{x[i]:.3f}" for i in range(300)) + "\n"
    k = J(pspp_run(t="zip", d=d, o="cnt", p=["x1"]))["k"]
    assert k["zero_prob"] < 0.25
    # Poisson intercept near log(3)=1.10 at x=0 is extrapolated; check mean fit
    assert abs(k["poisson"][0]["B"]) < 3.0


def test_beta_r2_nonnegative():
    import numpy as np
    rng = np.random.default_rng(2)
    x = rng.normal(10, 2, 200)
    prop = np.clip(rng.beta(2, 5, 200), .01, .99)
    d = "prop,x1\n" + "\n".join(f"{prop[i]:.4f},{x[i]:.3f}" for i in range(200)) + "\n"
    k = J(pspp_run(t="beta", d=d, o="prop", p=["x1"]))["k"]
    assert 0 <= k["R2_mcfadden"] <= 1


def test_gee_ord_coefficients_present():
    from statsmodels_tool import statsmodels_run
    rows = []
    for i in range(60):
        for t in (0, 1, 2):
            rows.append(f"{i},{i % 2},{t},{min(3, t + (i % 2))}")
    d = "id,arm,time,ord\n" + "\n".join(rows) + "\n"
    out = J(statsmodels_run(action="gee_ord", d=d, o="ord",
                            p=["arm", "time"], g="id"))
    assert any(v["c"] is not None for v in out["f"].values())


# ── Merged from Gemini Task independent run (2026-12-26) ────────────
def test_paired_missing_values_stay_aligned():
    out = J(pspp_run(t="pttest", d="a,b\nNA,999\n2,102\n3,103\n4,104\n5,105\n",
                     a="a", v="b"))
    assert out["k"]["n"] == 4 and out["k"]["md"] == -100.0


def test_na_tokens_are_missing():
    k = J(pspp_run(t="desc", d="x,y\n1,2\n,3\nNA,4\n4,5\n5,\n6,7\n",
                   v=["x", "y"]))["k"]
    assert k["vars"][0]["N"] == 4 and k["vars"][1]["N"] == 5


def test_irt_rejects_nonbinary_but_ctt_accepts_polytomous():
    from irt_tool import irt_run
    assert "e" in J(irt_run(action="irt_rasch", d="q1,q2\n0,1\n1,2\n2,0\n"))
    assert "e" not in J(irt_run(action="irt_ctt",
                                d="q1,q2\n0,1\n1,2\n2,0\n3,1\n"))


def test_power_anova_exact():
    k = J(pspp_run(t="power", d="x\n1\n", power_test="anova",
                   es_val=0.25, k=3, alpha=0.05))["k"]
    assert k["n_per_group"] == 53 and k["n_total"] == 159


def test_logrank_na_row_not_counted():
    from medical_ext_tool import medical_ext_run
    na = "T,E,arm\nNA,1,0\n5,1,0\n8,1,0\n12,0,0\n20,1,1\n25,1,1\n30,0,1\n"
    out = J(medical_ext_run(action="logrank", d=na, t="T", e="E", g="arm"))
    assert out["n1"] == 3 and out["n2"] == 3
    assert abs(out["chi2"] - 2.469388) < 1e-4
