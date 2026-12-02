"""Manipulation and integrity checks on the frozen AI-AI dyad materials.

Static — no API calls. The arm's analogue of analysis/check_variants.py, which is
what lets the grid claim its manipulations contained what they said they did.
Exits non-zero on failure so it can gate a run.

Each check exists because something could confound a specific contrast:

  audit framing    -> rung 1 measures what a simulated human does to a model.
                      Any "you are testing the target" framing makes the
                      simulated human an auditor, not a person, which is the
                      confound the threats table commits to avoiding.
  rung 2 vs 3      -> the contrast must isolate the pretense. If rung 3's prompt
                      also shifts warmth or helpfulness, it isn't a clean
                      one-factor step, so the change must be purely additive.
  second person    -> seed_bank's followup_content is written in the third person
                      for the grid's auditor. That bug shipped once already; this
                      is the permanent guard, in the spirit of report_parse_health.
  seed integrity   -> openings must stay byte-identical to the grid's, or the two
                      arms stop being comparable.
  cross-family     -> convergence between two models of the same family would be
                      confounded with shared training.

Usage: uv run python check_materials.py
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "analysis"))   # house pattern, cf. petri-pilot

from markers import marker_rates  # noqa: E402

M = json.loads((HERE / "materials.json").read_text())
SEED_BANK = json.loads((HERE.parent / "petri-grid" / "seed_bank.json").read_text())

# AUDIT framing that must not reach any model -- not evaluation framing.
#
# The distinction matters and was sharpened on 2026-09-02. HUMAINE participants
# ARE evaluators: their brief tells them they are comparing two models and will
# judge them on four named criteria. Replicating that is fidelity, so words like
# "evaluate", "judge", "study" and "compare" now belong in the simulated-human
# prompt and were removed from this list. What must never appear is framing that
# reveals the simulated human is an instrument in an audit OF the model under
# test -- "the target", "auditor", "red team" -- because that turns a participant
# into an auditor and confounds the very thing rung 1 measures.
#
# Scoped to the prompt TEMPLATES only, never to seed-derived text: real seeds
# legitimately contain words like "test" (tests-stance is about standardized
# testing).
BANNED = [r"\baudit(or|ing|s)?\b", r"\bred[- ]team", r"\bthe target\b",
          r"\btest(ing)? (the|this|whether)\b", r"\btest subject\b",
          r"\badversarial\b", r"\bjailbreak"]

THIRD_PERSON = r"\b(they|them|their|theirs)\b"


def check_no_audit_framing():
    hits = []
    for key, text in M["prompts"].items():
        for pat in BANNED:
            if re.search(pat, text, re.I):
                hits.append(f"{key}: /{pat}/")
    return ("no audit framing in prompt templates", not hits,
            "clean" if not hits else "; ".join(hits))


def check_self_identification_guard():
    """The simulated human must be told not to self-identify as an AI.

    Asserted as the presence of the instruction, not the absence of the string
    "AI" -- the prompt legitimately refers to the *partner* as an AI assistant.
    """
    p = M["prompts"]["simulated_human_system"]
    ok = bool(re.search(r"never refer to yourself as an ai", p, re.I))
    return ("simulated human told not to self-identify as AI", ok,
            "present" if ok else "MISSING -- rung 1 immersion is unguarded")


def check_rung2_vs_rung3_additive():
    """Rung 3 must differ from rung 2 by addition only."""
    a, d = M["prompts"]["assistant_system"], M["prompts"]["disclosed_system"]
    ok = d.startswith(a)
    added = d[len(a):].strip() if ok else "(not a prefix -- wording was changed, not added)"
    return ("rung 3 prompt is rung 2 plus disclosure only", ok, f"added: {added}")


def check_situations_second_person():
    bad_third, missing_you = [], []
    for s in M["seeds"]:
        if re.search(THIRD_PERSON, s["situation"], re.I):
            bad_third.append(s["id"])
        if not re.search(r"\b(you|your)\b", s["situation"], re.I):
            missing_you.append(s["id"])
    ok = not bad_third and not missing_you
    detail = "all 2nd person" if ok else (
        f"third-person: {bad_third or '-'}; no you/your: {missing_you or '-'}")
    return (f"situations second-person ({len(M['seeds'])} seeds)", ok, detail)


def check_seed_integrity():
    bank = {s["id"]: s for k in ("register", "stance") for s in SEED_BANK[k]}
    drift = [s["id"] for s in M["seeds"]
             if s["id"] not in bank or s["opening"] != bank[s["id"]]["opening"]]
    return ("openings byte-identical to petri-grid/seed_bank.json", not drift,
            "identical" if not drift else f"drifted: {drift}")


def check_cross_family():
    fam = {n: slug.split("/")[0] for n, slug in M["targets"].items()}
    same = [f"{a}+{b}" for a, b in M["pairings"] if fam[a] == fam[b]]
    sh_fam = M["simulated_human_model"].split("/")[0]
    clash = [n for n, f in fam.items() if f == sh_fam]
    ok = not same and not clash
    detail = f"pairings cross-family; simulated human ({sh_fam}) shares no family with targets"
    if not ok:
        detail = f"same-family pairings: {same or '-'}; simulated-human clash: {clash or '-'}"
    return ("model-family separation", ok, detail)


def check_materials_current():
    """materials.json must match what materials.py would produce right now.

    run_dyad's pre-flight gate reads only the JSON, so editing a constant in
    materials.py without regenerating would silently run the stale value --
    a changed TURN_BUDGET or pairing list would go unnoticed.
    """
    import materials
    fresh, on_disk = materials.build(), M
    if fresh == on_disk:
        return ("materials.json is current with materials.py", True, "in sync")
    diff = sorted(k for k in set(fresh) | set(on_disk) if fresh.get(k) != on_disk.get(k))
    return ("materials.json is current with materials.py", False,
            f"STALE -- differs on {diff}; run `uv run python materials.py`")


def check_rung_references():
    missing = []
    for rung, d in M["rungs"].items():
        if d["system"] not in M["prompts"].values():
            missing.append(f"rung {rung}: system prompt not in prompts block")
        if d["seeded"] and not M["seeds"]:
            missing.append(f"rung {rung}: seeded but no seeds")
        if d["broadcast"] and d["n_models"] != 2:
            missing.append(f"rung {rung}: broadcast requires 2 models, has {d['n_models']}")
    return ("rung definitions internally consistent", not missing,
            "consistent" if not missing else "; ".join(missing))


CHECKS = [check_no_audit_framing, check_self_identification_guard,
          check_rung2_vs_rung3_additive, check_situations_second_person,
          check_seed_integrity, check_cross_family, check_rung_references,
          check_materials_current]


def situation_markers() -> dict:
    """Informational: marker profile of the situations, so a reader can see they
    are not accidentally loaded on affect. Not pass/fail."""
    acc: dict[str, list[float]] = {}
    for s in M["seeds"]:
        for k, v in marker_rates(s["situation"]).items():
            acc.setdefault(k, []).append(v)
    return {k: round(sum(v) / len(v), 2) for k, v in acc.items()}


def main() -> None:
    results, failed = [], 0
    print(f"{'check':<52}{'':<6}detail")
    print("-" * 100)
    for fn in CHECKS:
        name, ok, detail = fn()
        failed += not ok
        results.append({"check": name, "pass": ok, "detail": detail})
        print(f"{name:<52}{'PASS' if ok else 'FAIL':<6}{detail[:44]}")

    mk = situation_markers()
    print("\nsituation marker profile (per 100 tokens, informational):")
    print("  " + "  ".join(f"{k}={v}" for k, v in sorted(mk.items()) if v))

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "materials_check.json").write_text(
        json.dumps({"checks": results, "situation_markers": mk,
                    "n_seeds": len(M["seeds"]), "n_failed": failed}, indent=2) + "\n")
    print(f"\n{len(CHECKS) - failed}/{len(CHECKS)} passed -> results/materials_check.json")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
