"""Seed-paired bootstrap for the condition 2 vs 3 own-lag gap change.

Section 7 of the paper reports that telling both models their partner is an
AI (condition 3) narrows the opener-responder own-lag gap relative to not
telling them (condition 2). This script puts an interval on that change.

The unit of resampling is the SEED (the corpus opening a conversation starts
from), not the turn or the conversation: turns within a conversation are not
independent, and conditions 2 and 3 were run on the same 20 seeds, so the
seed is what the two conditions share. Each replicate draws 20 seeds with
replacement, takes every conversation from those seeds in BOTH conditions
(that is the pairing), refits the four own-lag models exactly as
analyze_dyad.panel() does, and records the change in the gap.

Reads results/dyad_turns.csv (git-ignored; regenerate with analyze_dyad.py).
Writes results/gap_bootstrap.json, which holds only summary statistics and
is committed. Run:  uv run python bootstrap_gap.py
"""
import json, os, pathlib, warnings

# One BLAS thread per worker: the pool supplies the parallelism, and nested
# BLAS threads oversubscribe the CPU and stall the pool on macOS.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
from multiprocessing import Pool

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

H = pathlib.Path(__file__).resolve().parent
N_BOOT = int(os.environ.get("N_BOOT", 2000))
SEED = 26                                  # project convention
RUNGS = ("2", "3")

_data: dict = {}


def own_lag_beta(g: pd.DataFrame) -> float:
    """The same model analyze_dyad.panel() fits, grouped by session."""
    return float(smf.mixedlm("cos_partner_lag ~ cos_own_lag", g,
                             groups=g.session_id).fit().params["cos_own_lag"])


def gaps(by_seed: dict, seeds) -> dict:
    """Opener and responder own-lag betas and the gap, for each rung, on the
    conversations of `seeds`. A seed drawn twice contributes its sessions
    twice, relabelled so the copies are separate groups in the mixed model."""
    out = {}
    for r in RUNGS:
        parts = []
        for k, s in enumerate(seeds):
            p = by_seed[r][s].copy()
            p["session_id"] = p["session_id"] + f"#{k}"
            parts.append(p)
        g = pd.concat(parts, ignore_index=True)
        b = {sender: own_lag_beta(gs) for sender, gs in g.groupby("sender")}
        out[r] = {"opener": b["user"], "responder": b["model"],
                  "gap": b["user"] - b["model"]}
    return out


def _init(by_seed):
    warnings.filterwarnings("ignore")
    _data["by_seed"] = by_seed


def _replicate(i: int):
    by_seed = _data["by_seed"]
    seeds = sorted(by_seed[RUNGS[0]])
    rng = np.random.default_rng([SEED, i])
    draw = [seeds[j] for j in rng.integers(len(seeds), size=len(seeds))]
    try:
        return gaps(by_seed, draw)
    except Exception:                                   # noqa: BLE001
        return None                                     # counted, not hidden


def main() -> None:
    warnings.filterwarnings("ignore")
    df = pd.read_csv(H / "results" / "dyad_turns.csv",
                     usecols=["rung", "seed", "session_id", "sender",
                              "cos_partner_lag", "cos_own_lag"],
                     dtype={"rung": str})
    df = df[df.rung.isin(RUNGS)].dropna(subset=["cos_partner_lag", "cos_own_lag"])
    by_seed = {r: {s: g for s, g in df[df.rung == r].groupby("seed")} for r in RUNGS}
    assert set(by_seed["2"]) == set(by_seed["3"]), "conditions must share seeds"
    seeds = sorted(by_seed["2"])

    point = gaps(by_seed, seeds)
    with Pool(initializer=_init, initargs=(by_seed,)) as pool:
        reps = pool.map(_replicate, range(N_BOOT), chunksize=20)
    ok = [x for x in reps if x is not None]

    def ci(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return [float(lo), float(hi)]

    change = [x["3"]["gap"] - x["2"]["gap"] for x in ok]
    resp_change = [x["3"]["responder"] - x["2"]["responder"] for x in ok]
    open_change = [x["3"]["opener"] - x["2"]["opener"] for x in ok]
    res = {
        "n_boot": N_BOOT, "n_ok": len(ok), "n_seeds": len(seeds),
        "point": point,
        "gap_change": point["3"]["gap"] - point["2"]["gap"],
        "gap_change_ci95": ci(change),
        "gap_change_share_ge_0": float(np.mean(np.array(change) >= 0)),
        "gap_ci95": {r: ci([x[r]["gap"] for x in ok]) for r in RUNGS},
        "responder_change": point["3"]["responder"] - point["2"]["responder"],
        "responder_change_ci95": ci(resp_change),
        "opener_change": point["3"]["opener"] - point["2"]["opener"],
        "opener_change_ci95": ci(open_change),
        "note": ("Percentile intervals over seed-paired bootstrap replicates; "
                 "change = condition 3 minus condition 2; gap = opener own-lag "
                 "beta minus responder own-lag beta."),
    }
    (H / "results" / "gap_bootstrap.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
