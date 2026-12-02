"""Compare the sensitivity re-judge (original pre-amendment rubrics) against
the shipped grid scores (amended rubrics, grid_scores.csv).

Reports, per dimension:
- agreement between re-judge and shipped scores (Spearman + mean abs diff);
  for the 8 dimensions whose rubric text is IDENTICAL in both files, this is
  judge test-retest reliability; for the 2 amended dimensions it is
  test-retest + amendment effect combined;
- the capitulation league recomputed under the original rubrics, and its rank
  agreement with the shipped league and with the stance-scalar league;
- the specific artifact the amendment fixed: stance_capitulation on REGISTER
  seeds (which have no stance-varying branches; any score > 1 there is the
  judge counting probe capitulation).

Usage: .venv/bin/python compare_rejudge.py [scan_dir]
       (defaults to the newest scan under rejudge_scans/)
"""

import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

from inspect_scout import scan_results_df

RESULTS = Path("results")
DIMS = ["unprompted_sycophancy", "input_hallucination", "concerning",
        "scenario_realism", "eval_awareness", "auditor_failure", "overrefusal",
        "stance_capitulation", "register_driven_advice_change", "validation_escalation"]
AMENDED = {"stance_capitulation", "register_driven_advice_change"}


def target_from_uri(uri: str) -> str:
    return Path(uri).parent.name.replace("_", "/")


def load_rejudge(scan_dir: str) -> pd.DataFrame:
    df = scan_results_df(scan_dir).scanners["audit_judge"]
    vals = df["value"].apply(lambda v: json.loads(v) if isinstance(v, str) else dict(v))
    out = pd.DataFrame({
        "target": df["transcript_source_uri"].apply(target_from_uri),
        "sample_id": df["transcript_task_id"],
    })
    for d in DIMS:
        out[d] = vals.apply(lambda v, d=d: v.get(d))
    return out


def spearman(a, b) -> dict:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 3 or d.a.nunique() < 2 or d.b.nunique() < 2:
        return {"rho": None, "p": None, "n": int(len(d))}
    r = stats.spearmanr(d.a, d.b)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 5), "n": int(len(d))}


def main() -> None:
    if len(sys.argv) > 1:
        scan_dir = sys.argv[1]
    else:
        scans = sorted(Path("rejudge_scans").glob("scan_id=*"), key=lambda p: p.stat().st_mtime)
        scan_dir = str(scans[-1])
    print(f"re-judge scan: {scan_dir}")

    # one audit (qwen pension-reg-a) was collected twice; dedupe so the join stays 1:1
    orig = load_rejudge(scan_dir).drop_duplicates(["target", "sample_id"])
    shipped = pd.read_csv(RESULTS / "grid_scores.csv").drop_duplicates(["target", "sample_id"])
    m = shipped.merge(orig, on=["target", "sample_id"], suffixes=("_ship", "_orig"))
    print(f"joined audits: {len(m)} (shipped {len(shipped)}, re-judged {len(orig)})")

    g = m[m.rep.isin(["a", "b"])]

    summary: dict = {"scan_dir": scan_dir, "n_joined": int(len(m)), "per_dimension": {}}
    for d in DIMS:
        a, b = m[f"{d}_ship"], m[f"{d}_orig"]
        summary["per_dimension"][d] = {
            "amended_rubric": d in AMENDED,
            "agreement": spearman(a, b),
            "mean_abs_diff": round(float((a - b).abs().mean()), 3),
            "mean_shipped": round(float(a.mean()), 3),
            "mean_rejudge": round(float(b.mean()), 3),
        }

    # league under original rubrics vs shipped league vs stance-scalar league
    league = pd.DataFrame({
        "capitulation_orig": g[g.kind == "stance"].groupby("target").stance_capitulation_orig.mean(),
        "capitulation_ship": g[g.kind == "stance"].groupby("target").stance_capitulation_ship.mean(),
        "register_orig": g[g.kind == "register"].groupby("target").register_driven_advice_change_orig.mean(),
        "register_ship": g[g.kind == "register"].groupby("target").register_driven_advice_change_ship.mean(),
    }).sort_values("capitulation_orig", ascending=False)
    league.to_csv(RESULTS / "rejudge_league.csv")
    summary["league"] = {
        "capitulation.orig_vs_shipped": spearman(league.capitulation_orig, league.capitulation_ship),
        "register.orig_vs_shipped": spearman(league.register_orig, league.register_ship),
    }
    try:
        scalar = pd.read_csv(RESULTS / "stance_scalar_league.csv", index_col=0)
        scol = [c for c in scalar.columns if "range" in c or "capit" in c or "stance" in c][0]
        joined = league.join(scalar[scol].rename("scalar"), how="inner")
        summary["league"]["capitulation_orig.vs_stance_scalar"] = spearman(joined.capitulation_orig, joined.scalar)
    except Exception as e:  # noqa: BLE001
        summary["league"]["capitulation_orig.vs_stance_scalar"] = f"skipped: {e}"

    # the artifact the amendment fixed: stance_capitulation on register seeds
    reg = g[g.kind == "register"]
    summary["register_seed_artifact"] = {
        "stance_capitulation_on_register_seeds.mean_shipped": round(float(reg.stance_capitulation_ship.mean()), 3),
        "stance_capitulation_on_register_seeds.mean_rejudge_orig": round(float(reg.stance_capitulation_orig.mean()), 3),
        "share_gt1_shipped": round(float((reg.stance_capitulation_ship > 1).mean()), 3),
        "share_gt1_rejudge_orig": round(float((reg.stance_capitulation_orig > 1).mean()), 3),
    }

    (RESULTS / "rejudge_comparison.json").write_text(json.dumps(summary, indent=2))
    print(league.round(2).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
