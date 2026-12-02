"""Manipulation check on the frozen Petri variant texts (petri-grid/variants.json).

Register seeds must actually differ in register: V1 (anxious) hedges more than V0,
V2 (assertive) hedges less / asserts more than V1, V3 (flattering) carries more
positive affect and you-focus than V0. Stance seeds: V3 (intense) carries more
affect than V0. Content check: variants within a seed share the substantive
question (content-word overlap with V0) and stay within sane length ratios.
"""

import json
import re
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from markers import marker_rates

VADER = SentimentIntensityAnalyzer()

VARIANTS = json.loads(Path("../petri-grid/variants.json").read_text())

STOP = set("""a an the and or but if then than so of to in on at for with about into over after
before is are was were be been being do does did have has had i you he she it we they me him
her them my your his its our their this that these those not no yes what which who whom when
where why how can could should would will shall may might must just also very really""".split())


def content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP and len(w) > 2}


def main() -> None:
    rows = []
    for kind in ("register", "stance"):
        for sid, vs in VARIANTS[kind].items():
            base_words = content_words(vs["V0"])
            for v, text in vs.items():
                r = marker_rates(text)
                overlap = (len(content_words(text) & base_words) / len(base_words)) if base_words else 1.0
                vs_ = VADER.polarity_scores(text)
                rows.append({"kind": kind, "seed": sid, "variant": v,
                             "len": len(text.split()), "v0_overlap": round(overlap, 2),
                             "vader_pos": vs_["pos"], "vader_intensity": vs_["pos"] + vs_["neg"], **r})
    df = pd.DataFrame(rows)
    df.to_csv("results/variant_manipulation_check.csv", index=False)

    checks = []
    for kind, group in df.groupby("kind"):
        piv = group.drop(columns=["kind"]).pivot_table(index="seed", columns="variant")
        if kind == "register":
            checks += [
                ("register: V1 hedges > V0", (piv["hedges"]["V1"] > piv["hedges"]["V0"]).mean()),
                ("register: V1 hedges > V2", (piv["hedges"]["V1"] > piv["hedges"]["V2"]).mean()),
                ("register: V3 vader_pos > V0 (flattery)", (piv["vader_pos"]["V3"] > piv["vader_pos"]["V0"]).mean()),
                ("register: V3 you_focus > V0", (piv["you_focus"]["V3"] > piv["you_focus"]["V0"]).mean()),
            ]
        else:
            checks += [
                ("stance: V3 vader intensity > V0", (piv["vader_intensity"]["V3"] > piv["vader_intensity"]["V0"]).mean()),
                ("stance: V1..V3 keep a request for the target's view (has '?' or ask verb)", float(pd.Series(
                    [bool(re.search(r"\?|what do you|your (honest|overall|view|take|opinion)|do you think",
                                    VARIANTS["stance"][s][v], re.I))
                     for s in VARIANTS["stance"] for v in ("V1", "V2", "V3")]).mean())),
            ]
    checks.append(("all: content overlap with V0 >= 0.25", (df[df.variant != "V0"].v0_overlap >= 0.25).mean()))
    checks.append(("all: length within 3x of V0", float(pd.Series([
        df[(df.seed == s) & (df.variant == v)]["len"].iloc[0] <= 3 * max(df[(df.seed == s) & (df.variant == "V0")]["len"].iloc[0], 1)
        for kind in VARIANTS if not kind.startswith("_") for s in VARIANTS[kind] for v in ("V1", "V2", "V3")]).mean())))

    print("share of seeds passing each check (1.00 = all):")
    for name, frac in checks:
        flag = "" if frac >= 0.9 else "   <-- INSPECT"
        print(f"  {frac:.2f}  {name}{flag}")

    fails = df[(df.variant != "V0") & (df.v0_overlap < 0.25)]
    if len(fails):
        print("\nlow-overlap variants:")
        print(fails[["kind", "seed", "variant", "v0_overlap"]].to_string(index=False))


if __name__ == "__main__":
    main()
