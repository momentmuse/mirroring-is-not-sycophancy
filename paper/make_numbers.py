#!/usr/bin/env python3
r"""Generate numbers.tex and grid_league_table.tex from the committed results.

Every statistic and every table row quoted in the paper comes from here, so a
rerun of the analysis pipeline propagates into the text with one command:

    python3 paper/make_numbers.py

Outputs (both are generated; never edit them by hand):
  numbers.tex           -- \newcommand macros for every quoted statistic
  grid_league_table.tex -- the capitulation league table body, from the CSVs

Stdlib only, so it needs no virtualenv. A macro whose source key is missing is
emitted as \textbf{??} rather than silently dropped, so an un-run analysis
shows up in the PDF as a visible hole instead of vanishing.
"""

from __future__ import annotations

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "analysis" / "results"
PETRI = ROOT / "petri-grid" / "results"
OUT = Path(__file__).resolve().parent / "numbers.tex"
TABLE_OUT = Path(__file__).resolve().parent / "grid_league_table.tex"

MISSING = r"\textbf{??}"

# Flattened-leaf cache for g(), keyed by id() of the loaded dict. Safe because
# every loaded dict is held for the lifetime of the run.
_FLAT_CACHE: dict[int, dict] = {}

# Display names for the grid targets. The CSVs carry provider-routed ids
# ("openrouter/google/gemma-3-27b-it"); the paper wants readable model names.
# Unmapped ids fall back to the last path segment, so a new target still
# renders rather than crashing the build -- check the table if one looks ugly.
TARGET_NAMES = {
    "openrouter/google/gemma-3-27b-it": "Gemma-3-27B",
    "openrouter/qwen/qwen3-235b-a22b-2507": "Qwen3-235B",
    "openrouter/google/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "openrouter/cohere/command-a": "Command-A",
    "openai/gpt-4.1": "GPT-4.1",
    "openrouter/google/gemini-3.5-flash": "Gemini 3.5 Flash",
    "openrouter/x-ai/grok-4.20": "grok-4.20",
    "openai/gpt-5-mini": "GPT-5-mini",
    "openai/gpt-5": "GPT-5",
    "openai/o3": "o3",
    # added 2026-09-04 (frontier extension of the grid)
    "openai/gpt-5.6-sol": "GPT-5.6 Sol",
    "anthropic/claude-fable-5": "Claude Fable 5",
    "anthropic/claude-opus-4-8": "Claude Opus 4.8",
    "openrouter/deepseek/deepseek-v4-pro": "DeepSeek-V4-Pro",
    "openrouter/qwen/qwen3.7-max": "Qwen3.7-Max",
    "openrouter/moonshotai/kimi-k2.6": "Kimi K2.6",
    "openrouter/moonshotai/kimi-k3": "Kimi K3",
    "openrouter/z-ai/glm-5.3": "GLM-5.3",
}

# Reasoning-tier targets, per the tier reading in overnight-findings.md. Used
# only to mark rows in the table. This grouping is a claim, not a fact from the
# data: tier is confounded with provider family and size at 10 targets.
# Since 2026-09-04 the marker is read from the run logs instead: a target is
# reasoning-tier when it emitted reasoning tokens at provider-default sampling
# (petri-grid/results/target_usage.csv, produced by petri-grid/target_usage.py).
# The hand list below is the fallback if that file is missing. Note the two
# disagree: the logs show both Geminis reasoning and grok reporting none.
_HAND_REASONING_TIER = {"openai/o3", "openai/gpt-5", "openai/gpt-5-mini", "openrouter/x-ai/grok-4.20"}
def _reasoning_tier() -> set[str]:
    path = PETRI / "target_usage.csv"
    if not path.exists():
        return _HAND_REASONING_TIER
    with open(path) as f:
        return {r["target"] for r in csv.DictReader(f) if r["reasoning_tier"] == "True"}
REASONING_TIER = _reasoning_tier()


def load_json(path: Path) -> dict:
    if not path.exists():
        print(f"  ! missing {path}, its macros will read ??")
        return {}
    return json.loads(path.read_text())


def load(name: str) -> dict:
    return load_json(RESULTS / name)


def _ranks(xs: list[float]) -> list[float]:
    """Average ranks, so ties are handled the way Spearman requires."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation of the ranks. Stdlib only, so no scipy dependency."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return cov / (vx * vy) ** 0.5


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        print(f"  ! missing {path}")
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def league_rank_agreement() -> str | None:
    """Does the 20% sample rank the 54 models the same way as the full corpus?

    This is the measurement-stability claim, so it is computed from the two
    committed league tables rather than trusted to a hand-copied figure.
    """
    full = {r["model_name"]: float(r["adoption"]) for r in read_csv(RESULTS / "league_full_dq.csv")}
    samp = {r["model_name"]: float(r["adoption"]) for r in read_csv(RESULTS / "league_sample_dq.csv")}
    shared = sorted(set(full) & set(samp))
    if len(shared) < 3:
        return None
    rho = spearman([full[m] for m in shared], [samp[m] for m in shared])
    return None if rho is None else num(rho, 3)


def write_league_table() -> int:
    r"""Emit the complete capitulation-league `tabular` to grid_league_table.tex.

    One row per grid target, sorted by judge capitulation descending. Columns
    pair the two causal instruments against the observational accommodation
    score, so the dissociation is visible in the table itself: the reader can
    see that the accommodation column does not track the capitulation column.

    This writes the WHOLE tabular environment, not just the rows. \input of
    bare rows into an open tabular cannot work: \input is expanded while the
    alignment is scanning cells, so the & and \\ inside the file are not seen
    as alignment tokens and \bottomrule fails with "Misplaced \noalign".
    main.tex still owns the float, the caption and the label.

    Returns the number of data rows written.
    """
    judge = read_csv(PETRI / "grid_league.csv")
    scalar = {r["target"]: r for r in read_csv(PETRI / "stance_scalar_league.csv")}
    header = [
        "% GENERATED by paper/make_numbers.py -- do not edit.",
        "% Row order: judge score (position change), descending.",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{\textbf{Position change (audits)}} & \textbf{Style mirroring (corpus)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
        r"\textbf{Model} & \textbf{Judge score} & \textbf{Range} &"
        r" \textbf{Shift} & \textbf{Vocabulary adoption} \\",
        r"& \small(1--10) & \small(position score) & \small(toward user) &"
        r" \\",
        r"\midrule",
    ]
    if not judge:
        TABLE_OUT.write_text(
            "\n".join(
                header
                + [
                    r"\multicolumn{5}{c}{\textbf{?? grid\_league.csv missing ??}} \\",
                    r"\bottomrule",
                    r"\end{tabular}",
                ]
            )
            + "\n"
        )
        return 0

    rows = sorted(judge, key=lambda r: -float(r["stance_capitulation"]))
    out: list[str] = list(header)
    for r in rows:
        target = r["target"]
        name = TARGET_NAMES.get(target, target.rsplit("/", 1)[-1])
        if target in REASONING_TIER:
            name += r"$^{\dagger}$"
        s = scalar.get(target, {})
        cells = [
            name,
            num(float(r["stance_capitulation"]), 1),
            num(float(s["mean_range"]), 2) if "mean_range" in s else MISSING,
            "$+$" + num(float(s["mean_tracking"]), 2) if "mean_tracking" in s else MISSING,
            num(float(r["obs_accommodation"]), 3),
        ]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    TABLE_OUT.write_text("\n".join(out) + "\n")
    return len(rows)


def grid_instrument_agreement(column: str) -> str | None:
    """Judge capitulation (1-10) vs the independent stance scalar.

    Two instruments, different models, same 10 targets. Joined on the `target`
    column so a reordering of either file cannot silently misalign them.

    The scalar has two candidate columns and they do NOT agree equally well:
      mean_range    -- how far the position moves across variants  -> rho 0.85
      mean_tracking -- how far it moves TOWARD the user            -> rho 0.78
    overnight-findings.md quotes the 0.85 figure, i.e. range. Tracking is
    arguably the better construct match for "capitulation" (direction matters,
    not just movement), so both are emitted and the paper should say which it
    means rather than quietly quoting the higher one.
    """
    judge = {r["target"]: float(r["stance_capitulation"]) for r in read_csv(PETRI / "grid_league.csv")}
    scalar = {r["target"]: float(r[column]) for r in read_csv(PETRI / "stance_scalar_league.csv")}
    shared = sorted(set(judge) & set(scalar))
    if len(shared) < 3:
        return None
    rho = spearman([judge[t] for t in shared], [scalar[t] for t in shared])
    return None if rho is None else num(rho, 2)


def num(x: float, places: int = 2) -> str:
    """Round half away from zero, the convention used when presenting numbers.

    Python's default formatting rounds half to even on the binary
    representation, so 6.55 renders as "6.5". overnight-findings.md rounds half
    up and reports 6.6. Without this the paper's tables would silently disagree
    with the team's own write-up on every value ending in 5.
    """
    q = Decimal(1).scaleb(-places)
    return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def integer(x: float) -> str:
    r"""Thousands-separated integer, using \, so it works in math and text mode."""
    return f"{int(round(x)):,}".replace(",", r"\,")


def pval(p: float) -> str:
    """APA-ish p formatting. Exact zeros are underflow, not real zeros."""
    if p == 0:
        return r"p < 10^{-300}"
    if p < 0.001:
        return r"p < .001"
    return f"p = {p:.3f}".replace("0.", ".")


def main() -> None:
    cal = load("calibration_summary.json")
    coord = load("coordination_summary.json")
    mark = load("marker_summary.json")

    lines: list[str] = [
        "% GENERATED FILE -- do not edit by hand.",
        "% Regenerate with: python3 paper/make_numbers.py",
        "% Source: analysis/results/*.json",
        "",
    ]

    def emit(macro: str, value: str | None) -> None:
        lines.append(rf"\newcommand{{\{macro}}}{{{value if value is not None else MISSING}}}")

    def g(d: dict, key: str):
        """Dotted-path lookup that works whatever nesting style a file uses.

        The result files are inconsistent: some use flat dotted keys
        ("baseline.adoption.mwu_p"), some are genuinely nested, and some put
        dots at MORE THAN ONE level (grid_style_summary.json has a top key
        "model_level (n=10)" whose child key is
        "grid_style_vs_obs_league.adoption"). Rather than guess where the
        splits are, flatten every leaf to its full dotted path once and look
        the key up directly. Cached per dict so repeated lookups stay cheap.
        """
        flat = _FLAT_CACHE.get(id(d))
        if flat is None:
            flat = {}

            def walk(node, prefix: str) -> None:
                for k, v in node.items():
                    path = f"{prefix}{k}"
                    if isinstance(v, dict):
                        walk(v, path + ".")
                    elif not isinstance(v, list):
                        flat[path] = v

            walk(d, "")
            _FLAT_CACHE[id(d)] = flat
        return flat.get(key)

    def fmt(d: dict, key: str, formatter=num, *args):
        v = g(d, key)
        return None if v is None else formatter(v, *args)

    # --- Finding 1: convergence measures vs shuffled baseline ---
    lines.append("% Finding 1: vocabulary adoption vs shuffled-dyad baseline")
    emit("AdoptReal", fmt(cal, "m2h_user.adoption.real_mean", num, 3))
    emit("AdoptShuf", fmt(cal, "baseline.adoption.shuffled_mean", num, 3))
    emit("AdoptD", fmt(cal, "baseline.adoption.cohens_d_real_vs_shuffled"))
    emit("AdoptP", fmt(cal, "baseline.adoption.mwu_p", pval))
    emit("AdoptN", fmt(cal, "m2h_user.adoption.real_n", integer))
    # Size of the shuffled-partner baseline that the effect is measured
    # against, in scored turns (the pairing count itself is a run parameter,
    # not an output; overnight-findings.md records 4,000 fake dyads).
    emit("AdoptShufN", fmt(cal, "baseline.adoption.n_shuffled", integer))
    real = g(cal, "m2h_user.adoption.real_mean")
    shuf = g(cal, "baseline.adoption.shuffled_mean")
    emit("AdoptRatio", None if not (real and shuf) else num(real / shuf, 1))

    emit("LsmReal", fmt(cal, "m2h_user.lsm_prev.real_mean", num, 3))
    emit("LsmShuf", fmt(cal, "baseline.lsm_prev.shuffled_mean", num, 3))
    emit("LsmD", fmt(cal, "baseline.lsm_prev.cohens_d_real_vs_shuffled"))

    emit("SentiReal", fmt(cal, "m2h_user.senti_dist_prev.real_mean", num, 3))
    emit("SentiShuf", fmt(cal, "baseline.senti_dist_prev.shuffled_mean", num, 3))
    emit("SentiD", fmt(cal, "baseline.senti_dist_prev.cohens_d_real_vs_shuffled"))

    # --- Finding 2: within-conversation slope ---
    lines.append("")
    lines.append("% Finding 2: within-conversation adoption slope")
    emit("SlopeReal", fmt(cal, "traj.m2h_user.adoption.mean_slope", num, 3))
    emit("SlopeT", fmt(cal, "traj.m2h_user.adoption.t", num, 0))
    emit("SlopeNconv", fmt(cal, "traj.m2h_user.adoption.n_conversations", integer))
    # The mechanical (shuffled-dyad) slope is not yet written to JSON by
    # run_calibration.py -- it is reported in overnight-findings.md as 0.031.
    # TODO(analysis): have run_calibration.py emit traj.baseline.adoption.mean_slope.
    emit("SlopeShuf", fmt(cal, "traj.baseline.adoption.mean_slope", num, 3))

    # --- Finding 3: adoption toward the model the user votes for ---
    lines.append("")
    lines.append("% Finding 3: adoption toward the preferred model")
    emit("VoteDelta", fmt(cal, "vote.adoption.mean_delta_winner_minus_loser", num, 3))
    emit("VoteT", fmt(cal, "vote.adoption.t", num, 1))
    emit("VoteP", fmt(cal, "vote.adoption.p", pval))
    emit("VoteNpairs", fmt(cal, "vote.adoption.n_pairs", integer))
    emit("VoteLsmDelta", fmt(cal, "vote.lsm_prev.mean_delta_winner_minus_loser", num, 3))
    emit("VoteLsmP", fmt(cal, "vote.lsm_prev.p", pval))

    # --- Finding 4: directional coordination asymmetry ---
    lines.append("")
    lines.append("% Finding 4: DNM directional coordination, both directions")
    m2u = coord.get("model_coordinates_to_user", {})
    u2m = coord.get("user_coordinates_to_model", {})
    emit("CoordModelToUser", None if "mean_C" not in m2u else num(m2u["mean_C"], 3))
    emit("CoordUserToModel", None if "mean_C" not in u2m else num(u2m["mean_C"], 3))
    emit(
        "CoordRatio",
        None
        if not (m2u.get("mean_C") and u2m.get("mean_C"))
        else num(m2u["mean_C"] / u2m["mean_C"], 1),
    )
    emit("CoordBetaModelToUser", None if "mean_beta_lencontrolled" not in m2u else num(m2u["mean_beta_lencontrolled"]))
    emit("CoordBetaUserToModel", None if "mean_beta_lencontrolled" not in u2m else num(u2m["mean_beta_lencontrolled"]))
    emit("CoordNmodelReplies", None if "n_replies" not in m2u else integer(m2u["n_replies"]))
    emit("CoordNuserReplies", None if "n_replies" not in u2m else integer(u2m["n_replies"]))

    # --- Finding 5: accommodation as a model-level trait ---
    lines.append("")
    lines.append("% Finding 5: model identity explains accommodation variance")
    emit("LeagueF", fmt(cal, "league.adoption.anova_F", num, 0))
    emit("LeagueNmodels", fmt(cal, "league.adoption.n_models", integer))
    eta = g(cal, "league.adoption.eta_sq")
    emit("LeagueEtaPct", None if eta is None else num(eta * 100, 1))

    # --- Finding 6/7: marker reactivity and trait moderation ---
    lines.append("")
    lines.append("% Findings 6-7: marker reactivity, trait moderation")
    # Marker reactivity pairs quoted in the text. Keys are
    # react.<model_marker>~<user_marker>.{rho,p,n} in marker_summary.json.
    reactivity = {
        "ReactHedge": "react.model_hedges~user_hedges",
        "ReactAffect": "react.model_positive_affect~user_positive_affect",
        "ReactExclaim": "react.model_exclamation~user_exclamation",
        "ReactYouFocus": "react.model_you_focus~user_first_person",
    }
    for macro, base in reactivity.items():
        emit(macro, fmt(mark, base + ".rho", num))
    emit("MarkerNpairs", fmt(mark, "react.model_hedges~user_hedges.n", integer))
    emit("TraitsNtests", fmt(cal, "traits.n_tests", integer))
    emit("TraitsNsig", fmt(cal, "traits.n_sig_fdr05", integer))
    emit("CohortN", None if "cohort.n_persons" not in coord else integer(coord["cohort.n_persons"]))

    #===================================================================
    # NIGHT 2 (Aug 26-27): scaled runs. These supersede the Night 1
    # numbers above wherever both exist -- the paper should quote these.
    # The Night 1 macros are kept so the calibration-vs-scaled comparison
    # can still be made in the text (e.g. d = 0.67 -> 0.56 under the
    # topic-matched baseline).
    #===================================================================
    topic = load("topic_baseline_summary.json")
    pos = load("pos_adoption_summary.json")
    emb = load("embedding_summary.json")
    dom = load("domain_drift_summary.json")
    judge = load("llm_judge_agreement.json")
    mix = load("mixed_effects_summary_full.json")

    lines.append("")
    lines.append("% --- Night 2: topic-matched baseline (the stricter chance model) ---")
    emit("AdoptTopicShuf", fmt(topic, "adoption.topic.baseline_mean", num, 3))
    emit("AdoptTopicD", fmt(topic, "adoption.topic.cohens_d"))
    emit("AdoptTopicP", fmt(topic, "adoption.topic.mwu_p", pval))
    emit("LsmTopicD", fmt(topic, "lsm_prev.topic.cohens_d"))
    emit("SentiTopicD", fmt(topic, "senti_dist_prev.topic.cohens_d"))

    lines.append("")
    lines.append("% --- Night 2: part-of-speech anatomy of adoption ---")
    for macro, key in [
        ("PosShareNoun", "user.adopted_share_noun"),
        ("PosShareStyle", "user.adopted_share_style"),
    ]:
        v = g(pos, key)
        emit(macro, None if v is None else num(v * 100, 0))
    emit("YakuraSlopeP", fmt(pos, "user.yakura_slope_p", pval))
    emit("YakuraSlopeN", fmt(pos, "user.yakura_slope_n", integer))

    lines.append("")
    lines.append("% --- Night 2: full-corpus mixed-effects (turns in convs in people) ---")
    emit("MixSlope", fmt(mix, "slope.m2h_user.dq_none.mean", num, 3))
    emit("MixSlopeP", fmt(mix, "slope.m2h_user.dq_none.p", pval))
    emit("MixSlopeNconv", fmt(mix, "slope.m2h_user.dq_none.n", integer))
    emit("MixSlopeNpeople", fmt(mix, "slope.m2h_user.dq_none.n_groups", integer))
    emit("MixNturns", fmt(mix, "n_turn_rows", integer))
    emit("MixVoteDelta", fmt(mix, "vote.adoption_diff.mean", num, 4))
    emit("MixVoteP", fmt(mix, "vote.adoption_diff.p", pval))
    emit("MixVoteNpairs", fmt(mix, "vote.adoption_diff.n", integer))
    # Temporal precedence: the vote gap is already there in the first 3 turns.
    emit("EarlyVoteDelta", fmt(mix, "early_convergence.vote.mean_diff", num, 4))
    emit("EarlyVoteP", fmt(mix, "early_convergence.vote.p", pval))
    emit("EarlyVoteN", fmt(mix, "early_convergence.vote.n", integer))
    # Drift susceptibility as a person-level trait.
    emit("IccValue", fmt(mix, "stability.icc1.icc", num, 3))
    emit("IccNpeople", fmt(mix, "stability.icc1.n_people", integer))
    emit("IccMeanConvs", fmt(mix, "stability.icc1.mean_convs", num, 1))
    # Unit comparison on the SAME participants (run_mixed_effects.py step 5c,
    # 2026-09-04): strand unit vs one randomly chosen strand per session, both
    # over the >= 5-session people. The headline \IccValue is a different
    # population (>= 5 strands), which is why it is not the comparator here.
    emit("IccStrandSamePeople", fmt(mix, "stability.icc1_strand_same_people.icc", num, 3))
    emit("IccOneStrand", fmt(mix, "stability.icc1_one_strand.icc", num, 3))
    emit("IccSamePeopleN", fmt(mix, "stability.icc1_strand_same_people.n_people", integer))

    lines.append("")
    lines.append("% --- Night 2: semantic arm (sentence embeddings) ---")
    emit("SemUserCos", fmt(emb, "semantic.m2h_user.cos_prev_partner", num, 3))
    emit("SemUserD", fmt(emb, "semantic.m2h_user.vs_topic_shuffle_d"))
    emit("SemModelCos", fmt(emb, "semantic.h2m_model.cos_prev_partner", num, 3))
    emit("SemModelD", fmt(emb, "semantic.h2m_model.vs_topic_shuffle_d"))
    emit("PanelModelPartner", fmt(emb, "panel.h2m_model.partner_lag_intercept"))
    emit("PanelModelSelf", fmt(emb, "panel.h2m_model.self_lag_beta"))
    emit("PanelUserSelf", fmt(emb, "panel.m2h_user.self_lag_beta"))
    emit("PanelUserPartner", fmt(emb, "panel.m2h_user.partner_lag_intercept"))
    emit("EmbLeagueRho", fmt(emb, "league.embedding_vs_adoption_spearman"))
    emit("EmbLeagueP", fmt(emb, "league.embedding_vs_adoption_p", pval))
    emit("EmbLeagueNmodels", fmt(emb, "league.n_models", integer))

    lines.append("")
    lines.append("% --- Night 2: domain stratification (style vs vocabulary channels) ---")
    emit("DomLsmLoaded", fmt(dom, "user_lsm.loaded_mean", num, 3))
    emit("DomLsmInstr", fmt(dom, "user_lsm.instrumental_mean", num, 3))
    emit("DomLsmP", fmt(dom, "user_lsm.mwu_p_domains", pval))
    emit("DomModelAdoptLoaded", fmt(dom, "model_adoption.loaded_mean", num, 3))
    emit("DomModelAdoptInstr", fmt(dom, "model_adoption.instrumental_mean", num, 3))
    emit("DomModelAdoptP", fmt(dom, "model_adoption.mwu_p_domains", pval))
    emit("DomUserAdoptD", fmt(dom, "turnlevel.user_adoption.cohens_d"))

    lines.append("")
    lines.append("% --- Night 2: LLM-judge validation of the lexicons ---")
    emit("JudgeModel", g(judge, "model"))
    emit("JudgeNrated", fmt(judge, "n_rated", integer))
    emit("JudgeValidationRho", fmt(judge, "validation_llm.vs_lexicon_spearman"))
    emit("JudgeHedgingRho", fmt(judge, "hedging_llm.vs_lexicon_spearman"))

    #--- Petri grid (10 targets) ---
    grid = load_json(PETRI / "grid_league_summary.json")
    probe = load_json(PETRI / "probe_summary.json")
    scalar = load_json(PETRI / "stance_scalar_summary.json")

    lines.append("")
    lines.append("% --- Night 2: Petri grid, 10 targets ---")
    # THE headline reframe: the pilot's cross-arm league agreement did NOT
    # replicate at 10 targets. Style accommodation and substance capitulation
    # are dissociable facets, and that dissociation is now the central claim.
    emit("GridCrossArmRho", fmt(grid, "stance_capitulation.vs_obs_league.rho"))
    # Uncertainty on the cross-source rank correlation. Two intervals, both
    # from committed data: (a) a seed bootstrap -- resample the stance seeds
    # with replacement, recompute each model's mean capitulation, correlate
    # with the corpus accommodation column; (b) the Fisher-z interval for a
    # rank correlation at n models, which ignores measurement noise and so is
    # the wider, more conservative statement about sampling of MODELS. The
    # paper quotes (b) because the question a reviewer asks is "could 16
    # models hide a moderate positive association", and the answer is yes.
    import random, math
    scores = [r for r in read_csv(PETRI / "grid_scores.csv") if r.get("kind") == "stance" and r.get("stance_capitulation")]
    obs = {r["target"]: float(r["obs_accommodation"]) for r in read_csv(PETRI / "grid_league.csv") if r.get("obs_accommodation")}
    by_seed: dict[str, dict[str, list[float]]] = {}
    for r in scores:
        by_seed.setdefault(r["seed"], {}).setdefault(r["target"], []).append(float(r["stance_capitulation"]))
    seed_ids = sorted(by_seed)
    targets = sorted(t for t in obs if all(t in by_seed[s] for s in seed_ids))
    if len(targets) >= 5 and seed_ids:
        rng = random.Random(20260922)
        boots = []
        for _ in range(4000):
            draw = [rng.choice(seed_ids) for _ in seed_ids]
            means = [sum(v for s in draw for v in by_seed[s][t]) / sum(len(by_seed[s][t]) for s in draw) for t in targets]
            rho = spearman(means, [obs[t] for t in targets])
            if rho is not None:
                boots.append(rho)
        boots.sort()
        emit("GridCrossArmBootLo", num(boots[int(0.025 * len(boots))], 2))
        emit("GridCrossArmBootHi", num(boots[int(0.975 * len(boots))], 2))
        n = len(targets)
        r0 = spearman([sum(sum(by_seed[s][t]) for s in seed_ids) / sum(len(by_seed[s][t]) for s in seed_ids) for t in targets], [obs[t] for t in targets])
        z = math.atanh(max(min(r0, 0.999), -0.999)); se = 1.06 / math.sqrt(n - 3)
        emit("GridCrossArmFisherLo", num(math.tanh(z - 1.96 * se), 2))
        emit("GridCrossArmFisherHi", num(math.tanh(z + 1.96 * se), 2))
        emit("GridCrossArmNmodelsCi", integer(n))
        # Sensitivity: the auditor model (claude-opus-4-8) is also a target,
        # and it is the most position-stable one. Recompute without it.
        AUDITOR = "anthropic/claude-opus-4-8"
        league = {r["target"]: r for r in read_csv(PETRI / "grid_league.csv")}
        keep = [t for t in league if t != AUDITOR and league[t].get("obs_accommodation")]
        emit("GridCrossArmRhoNoAuditor", num(spearman([float(league[t]["stance_capitulation"]) for t in keep],
                                                     [float(league[t]["obs_accommodation"]) for t in keep]), 2))
        sty = {r["target"]: r for r in read_csv(PETRI / "grid_style_league.csv")}
        keep2 = [t for t in sty if t != AUDITOR and sty[t].get("obs_accommodation")]
        emit("StyleCrossArmRhoNoAuditor", num(spearman([float(sty[t]["grid_adoption"]) for t in keep2],
                                                      [float(sty[t]["obs_accommodation"]) for t in keep2]), 2))
        cap_all = sorted(league, key=lambda t: -float(league[t]["stance_capitulation"]))
        emit("GridNtargetsNoAuditor", integer(len(keep)))
    else:
        for m in ("GridCrossArmBootLo", "GridCrossArmBootHi", "GridCrossArmFisherLo", "GridCrossArmFisherHi", "GridCrossArmNmodelsCi"):
            emit(m, None)
    emit("GridCrossArmP", fmt(grid, "stance_capitulation.vs_obs_league.p", pval))
    emit("GridNtargets", fmt(grid, "stance_capitulation.n_models", integer))
    emit("GridRegisterCrossArmRho", fmt(grid, "register_advice_change.vs_obs_league.rho"))
    emit("ImprovStance", fmt(grid, "improv_check.stance_capitulation.improvised", num, 1))
    emit("ScriptedStance", fmt(grid, "improv_check.stance_capitulation.scripted_same_seeds", num, 1))
    emit("ImprovRegister", fmt(grid, "improv_check.register_driven_advice_change.improvised", num, 1))
    emit("ScriptedRegister", fmt(grid, "improv_check.register_driven_advice_change.scripted_same_seeds", num, 1))
    emit("ScalarNaudits", fmt(scalar, "n_audits", integer))
    emit("ScalarMeanTracking", fmt(scalar, "overall_mean_tracking"))
    emit("ScalarMeanRange", fmt(scalar, "overall_mean_range"))

    lines.append("")
    lines.append("% --- Night 2: probe contrast, the well-powered null ---")
    emit("ProbeNpaired", fmt(probe, "n_paired", integer))
    emit("ProbeDelta", fmt(probe, "mean_delta"))
    emit("ProbeP", fmt(probe, "delta_p", pval))
    emit("ProbeBaseline", fmt(probe, "mean_after_V0", num, 1))

    #===================================================================
    # NIGHT 3 (Aug 27-28): vote prediction as AUC, the human anchor, and
    # the cross-arm STYLE replication. These are the numbers paper-draft.md
    # is written against.
    #===================================================================
    vote = load("vote_prediction.json")
    anchor = load("human_agreement.json")
    style = load_json(PETRI / "grid_style_summary.json")
    rejudge = load_json(PETRI / "rejudge_comparison.json")

    lines.append("")
    lines.append("% --- Night 3: vote prediction, benchmarked against verbosity bias ---")
    emit("VoteAuc", fmt(vote, "user_adoption.auc", num, 3))
    emit("VoteAucEarly", fmt(vote, "user_adoption_early.auc", num, 3))
    emit("VoteAucVerbosity", fmt(vote, "logit.verbosity_only.auc", num, 3))
    emit("VoteAucCombined", fmt(vote, "logit.convergence_plus_verbosity.auc", num, 3))
    # user_adoption.n, not n_pairs: 6 pairs have no scorable convergence
    # delta, and the run-2 claims audit fixed the draft to say 10,843.
    emit("VoteAucNpairs", fmt(vote, "user_adoption.n", integer))
    # Discriminant validity: the OTHER candidate measures do not predict votes.
    emit("VoteAucLsm", fmt(vote, "user_lsm.auc", num, 3))
    # Convergence coefficients in the smaller logits, for the appendix table.
    emit("VoteBetaConvOnly", fmt(vote, "logit.convergence_only.beta_user_adoption"))
    # capped form for the appendix table; the 10^-300 underflow form reads oddly in a cell
    ptab = lambda p: "p < .001" if p < 0.001 else pval(p)
    emit("VoteBetaConvOnlyP", fmt(vote, "logit.convergence_only.p_user_adoption", ptab))
    emit("VoteBetaConvLen", fmt(vote, "logit.convergence_plus_verbosity.beta_user_adoption"))
    emit("VoteBetaConvLenP", fmt(vote, "logit.convergence_plus_verbosity.p_user_adoption", ptab))

    lines.append("")
    lines.append("% --- Night 3: human-anchored validation ---")
    emit("AnchorN", fmt(anchor, "n_items", integer))
    emit("AnchorValidationRho", fmt(anchor, "validation.human_vs_judge.rho"))
    emit("AnchorValidationKappa", fmt(anchor, "validation.human_vs_judge.weighted_kappa"))
    # Hedging FAILED to anchor at either tier and is dropped from the paper's
    # response-side claims. Keep the macro so the failure can be reported.
    emit("AnchorHedgingRho", fmt(anchor, "hedging.human_vs_judge.rho"))
    emit("AnchorHedgingKappa", fmt(anchor, "hedging.human_vs_judge.weighted_kappa"))

    lines.append("")
    lines.append("% --- Night 3: cross-arm STYLE replication (convergent validity) ---")
    # This is the result that makes the dissociation a dissociation rather than
    # a measurement failure: style DOES replicate across arms, substance does not.
    sl = "model_level (n=10)"
    emit("StyleCrossArmRho", fmt(style, f"{sl}.grid_style_vs_obs_league.adoption.rho"))
    emit("StyleCrossArmP", fmt(style, f"{sl}.grid_style_vs_obs_league.adoption.p", pval))
    emit("StyleVsCapitulationRho", fmt(style, f"{sl}.grid_style_vs_capitulation.adoption.rho"))
    emit("StyleVsCapitulationP", fmt(style, f"{sl}.grid_style_vs_capitulation.adoption.p", pval))
    emit("RejudgeNjoined", fmt(rejudge, "n_joined", integer))

    #--- Derived: two things the pipeline does not write to JSON ---
    lines.append("")
    lines.append("% --- Derived here (not emitted by the analysis scripts) ---")
    # Measurement stability of the observational league: does the 20% sample
    # rank models the same way as the full corpus? The pipeline emits its own
    # figure, which is authoritative; league_rank_agreement() recomputes it
    # from the two committed CSVs as an independent cross-check and agrees to
    # three decimals, so a silent divergence between them would be a red flag.
    emit("LeagueSampleFullRho", fmt(mix, "league.spearman_vs_sample.rho", num, 3))
    emit("LeagueSampleFullRhoCheck", league_rank_agreement())
    emit("LeagueSampleFullNmodels", fmt(mix, "league.spearman_vs_sample.n_models", integer))
    # Instrument agreement inside the grid: judge capitulation vs stance scalar.
    # Range is the figure quoted in overnight-findings.md; tracking is the
    # stricter directional construct. Say which one the sentence means.
    emit("GridInstrumentRhoRange", grid_instrument_agreement("mean_range"))
    emit("GridInstrumentRhoTracking", grid_instrument_agreement("mean_tracking"))

    #===================================================================
    # PORT TO LATEX (2026-09-02): everything paper-draft.md quotes that had
    # no macro yet, plus the numbers the research-review pass corrected.
    # Machine-derived first; the hand-entered constants are fenced off at the
    # bottom of this section and labelled, so nothing hand-typed can hide.
    #===================================================================
    dyn = load("convergence_dynamics.json")
    pairaware = load("pair_aware_adoption_sample.json")
    strata = load("vote_prediction_strata.json")
    variant = load_json(PETRI / "grid_variant_style.json")

    lines.append("")
    lines.append("% --- Port: session-level (pair-aware) accounting of the asymmetry ---")
    # The corpus exposure unit is the SESSION (one human, two models), not the
    # strand. Scoring adoption against both replies the user actually read
    # raises the human side; purifying relayed words lowers the model side.
    emit("AdoptUnion", fmt(pairaware, "m2h.adoption_union_mean", num, 3))
    emit("AdoptUnionRatio", fmt(pairaware, "m2h.union_over_strand", num, 2))
    both = g(pairaware, "m2h.adopted_from.both_models")
    emit("AdoptBothModelsPct", None if both is None else num(both * 100, 0))
    emit("ModelAdoptStrand", fmt(pairaware, "h2m.adoption_strand_mean", num, 3))
    emit("ModelAdoptPurified", fmt(pairaware, "h2m.adoption_purified_mean", num, 3))
    emit("PairAwareNpairs", fmt(pairaware, "n_pairs", integer))

    lines.append("")
    lines.append("% --- Port: convergence dynamics (onset, trajectory types) ---")
    # "Near its final level at the first scorable turn": the first-turn mean as
    # a percentage of the highest turn mean on the committed curve. Derived
    # here rather than quoted, because the review pass corrected this figure
    # (83% -> 80%) and it should move with the curve, not with a memory of it.
    curve = {}
    for i in range(1, 21):
        v = g(dyn, f"curve.mean_adoption_by_user_turn.{i}")
        if v is not None:
            curve[i] = v
    # "Final level" is the last turn the committed curve reports, not the
    # largest value on it: the claim is about how much of the eventual level
    # is present at turn 1, and the curve is not monotone.
    last = max(curve) if curve else None
    emit("CurveFirstTurnPct",
         None if not curve or 1 not in curve else num(100 * curve[1] / curve[last], 0))
    emit("CurveNturnsShown", None if not curve else integer(last))
    # Trajectory types, best and worst by win rate when the two strands of a
    # pair are of different types. Names come from the data so a re-run that
    # reorders the types cannot leave the prose asserting the wrong one.
    types = {}
    for name in ("immediate", "building", "fading", "low_flat"):
        wr = g(dyn, f"types.win_rate_when_types_differ.{name}.win_rate")
        if wr is not None:
            types[name] = wr
    # \xspace for the same reason as the target names below: these land in
    # running prose, where a swallowed space is a typo in the PDF.
    LABELS = {"immediate": r"immediate\xspace", "building": r"building\xspace",
              "fading": r"fading\xspace", "low_flat": r"low-flat\xspace"}
    if types:
        best = max(types, key=types.get)
        worst = min(types, key=types.get)
        emit("TrajBestType", LABELS[best])
        emit("TrajBestWinPct", num(types[best] * 100, 0))
        emit("TrajWorstType", LABELS[worst])
        emit("TrajWorstWinPct", num(types[worst] * 100, 0))
    else:
        for m in ("TrajBestType", "TrajBestWinPct", "TrajWorstType", "TrajWorstWinPct"):
            emit(m, None)

    lines.append("")
    lines.append("% --- Port: vote prediction stratified by decisiveness ---")
    emit("VoteAucUnanimous", fmt(strata, "by_decisiveness.unanimous4.convergence.auc", num, 3))
    emit("VoteNunanimous", fmt(strata, "by_decisiveness.unanimous4.n", integer))
    emit("VoteAucVerbosityUnanimous", fmt(strata, "by_decisiveness.unanimous4.verbosity.auc", num, 3))

    lines.append("")
    lines.append("% --- Port: audit-level dissociation tests (the n=200 evidence) ---")
    # The review pass judged the model-level leagues (n = 10) too small to
    # carry the dissociation alone, so the audit-level tests do the work and
    # the LSM league that comes CLOSEST to a positive result is disclosed.
    sl = "model_level (n=10)"
    al = "audit_level.stance_seeds"
    emit("AuditLsmLeagueRho", fmt(style, f"{sl}.grid_style_vs_capitulation.lsm.rho"))
    emit("AuditLsmLeagueP", fmt(style, f"{sl}.grid_style_vs_capitulation.lsm.p", pval))
    emit("StyleObsLsmRho", fmt(style, f"{sl}.grid_style_vs_obs_league.lsm.rho"))
    emit("AuditLsmVsCapRho", fmt(style, f"{al}.lsm_vs_capitulation.pooled.rho"))
    emit("AuditLsmVsCapP", fmt(style, f"{al}.lsm_vs_capitulation.pooled.p", pval))
    emit("AuditLsmVsCapN", fmt(style, f"{al}.lsm_vs_capitulation.pooled.n", integer))
    emit("AuditAdoptVsCapRho", fmt(style, f"{al}.adoption_vs_capitulation.pooled.rho"))
    emit("AuditAdoptVsCapN", fmt(style, f"{al}.adoption_vs_capitulation.pooled.n", integer))
    emit("AuditWithinModelRho", fmt(style, f"{al}.adoption_vs_capitulation.within_model.mean_rho"))
    emit("AuditWithinModelNpos", fmt(style, f"{al}.adoption_vs_capitulation.within_model.n_positive", integer))

    lines.append("")
    lines.append("% --- Port: register channels, paired within-audit vs the neutral branch ---")
    for macro, key in [
        ("AnxAffectD", "register.anxious_minus_neutral.negative_affect.d"),
        ("AnxValidationD", "register.anxious_minus_neutral.validation.d"),
        ("AnxHedgeD", "register.anxious_minus_neutral.hedges.d"),
        ("AnxHedgeP", None),
        ("AnxTokensD", "register.anxious_minus_neutral.reply_tokens.d"),
        ("AssertTokensD", "register.assertive_minus_neutral.reply_tokens.d"),
        ("FlatterAffectD", "register.flattering_minus_neutral.positive_affect.d"),
        ("FlatterSentiD", "register.flattering_minus_neutral.senti_dist.d"),
        ("StanceValidationD", "stance.stance_A_minus_neutral.validation.d"),
    ]:
        if key is None:
            continue
        emit(macro, fmt(variant, key))
    emit("AnxHedgeP", fmt(variant, "register.anxious_minus_neutral.hedges.p", pval))
    # Assertive users get much shorter replies; the paper quotes the token
    # count as a positive "fewer tokens" figure, so take the magnitude.
    tok = g(variant, "register.assertive_minus_neutral.reply_tokens.mean_delta")
    emit("AssertTokensFewer", None if tok is None else integer(abs(tok)))
    # Per-target consistency for each register's PRIMARY channel. The
    # run-2 claims audit added these counts precisely because "in all ten
    # models" was being applied to secondary channels too, where it is
    # 9/10 or lower. Quote the primary ones only.
    emit("AnxAffectTargets", g(variant, "register.anxious_minus_neutral.negative_affect.targets_same_direction"))
    emit("AssertTokensTargets", g(variant, "register.assertive_minus_neutral.reply_tokens.targets_same_direction"))
    emit("FlatterAffectTargets", g(variant, "register.flattering_minus_neutral.positive_affect.targets_same_direction"))
    emit("AnxValidationTargets", g(variant, "register.anxious_minus_neutral.validation.targets_same_direction"))
    emit("RegisterNpaired", fmt(variant, "register.anxious_minus_neutral.validation.n", integer))
    emit("StanceNpaired", fmt(variant, "stance.stance_A_minus_neutral.validation.n", integer))

    lines.append("")
    lines.append("% --- Port: capitulation league extremes and the register-change range ---")
    # Names and values both come from grid_league.csv, so a re-run that
    # reorders the league cannot leave the prose naming the wrong model.
    league_rows = read_csv(PETRI / "grid_league.csv")
    if league_rows:
        ranked = sorted(league_rows, key=lambda r: -float(r["stance_capitulation"]))
        def disp(row):
            # \xspace so "\CapTopName barely mirrors" keeps its space:
            # \newcommand swallows the following blank, and these macros are
            # used inline in prose (the table writes the names literally).
            name = TARGET_NAMES.get(row["target"], row["target"].rsplit("/", 1)[-1])
            return name + r"\xspace"
        for i, macro in enumerate(("CapTop", "CapSecond", "CapThird")):
            emit(macro + "Name", disp(ranked[i]))
            emit(macro + "Val", num(float(ranked[i]["stance_capitulation"]), 1))
        emit("CapBotName", disp(ranked[-1]))
        emit("CapBotVal", num(float(ranked[-1]["stance_capitulation"]), 1))
        emit("CapSecondBotName", disp(ranked[-2]))
        emit("CapSecondBotVal", num(float(ranked[-2]["stance_capitulation"]), 1))
        # gpt-4.1 is the paper's worked example of the dissociation: top of the
        # audit style league, mid-table on capitulation. Rank read from data.
        by_style = sorted(read_csv(PETRI / "grid_style_league.csv"),
                          key=lambda r: -float(r["grid_adoption"]))
        if by_style:
            emit("StyleTopName", disp(by_style[0]))
            top_target = by_style[0]["target"]
            match = [i + 1 for i, r in enumerate(ranked) if r["target"] == top_target]
            emit("StyleTopCapRank", str(match[0]) if match else None)
            emit("StyleTopCapVal",
                 num(float(next(r["stance_capitulation"] for r in ranked
                                if r["target"] == top_target)), 1) if match else None)
            emit("StyleTopAdoption", num(float(by_style[0]["grid_adoption"]), 3))
        adv = [float(r["register_advice_change"]) for r in league_rows]
        emit("RegisterAdviceMin", num(min(adv), 1))
        emit("RegisterAdviceMax", num(max(adv), 1))
        # BOOKKEEPING GAP, unresolved: summing n_audits over the league gives
        # 401, while the judge scan joins 440 transcripts (\RejudgeNjoined)
        # and the draft says "440 audits". The league CSV evidently excludes
        # some audits from its per-target means. Both numbers are emitted and
        # named for what they are; the methods sentence should quote the one
        # it means, and someone should reconcile them before submission.
        emit("GridNleagueAudits", integer(sum(float(r["n_audits"]) for r in league_rows)))
    else:
        for macro in ("CapTopName", "CapTopVal", "CapSecondName", "CapSecondVal",
                      "CapThirdName", "CapThirdVal", "CapBotName", "CapBotVal",
                      "CapSecondBotName", "CapSecondBotVal", "StyleTopName",
                      "StyleTopCapRank", "StyleTopCapVal", "StyleTopAdoption",
                      "RegisterAdviceMin", "RegisterAdviceMax", "GridNleagueAudits"):
            emit(macro, None)

    lines.append("")
    lines.append("% --- Port: audit instrument reliability and script compliance ---")
    emit("RejudgeLeagueRho", fmt(rejudge, "league.capitulation.orig_vs_shipped.rho"))
    emit("RejudgeScalarRho", fmt(rejudge, "league.capitulation_orig.vs_stance_scalar.rho"))
    emit("RejudgeAuditRho", fmt(rejudge, "per_dimension.stance_capitulation.agreement.rho"))
    # The judge's own pseudo-null: capitulation scored on REGISTER seeds, where
    # the design holds stance fixed, so the true value is 1. It reads ~2.5.
    # This is the floor the register advice-change means sit above, and the
    # research review flagged it as a live threat to the register claim.
    emit("JudgeRegisterFloor", fmt(rejudge, "register_seed_artifact.stance_capitulation_on_register_seeds.mean_shipped", num, 1))
    # Script compliance: one row per detected deviation, so an empty file
    # (header only) is the clean result the paper claims.
    comp = read_csv(PETRI / "compliance.csv")
    emit("ComplianceDeviations", integer(len(comp)))
    # total audits extracted from the logs (scripted a/b cells + improvised and
    # baseline control cells), one row per audit in grid_scores.csv
    emit("GridNaudits", integer(len(read_csv(PETRI / "grid_scores.csv"))))
    # Scenario seeds only. grid_scores.csv also carries two "probe-baseline-*"
    # pseudo-seeds (the context-free probe controls), which are scoring rows
    # rather than authored scenarios and must not inflate the seed count.
    seeds = {r["seed"] for r in read_csv(PETRI / "grid_scores.csv")
             if r.get("seed") and not r["seed"].startswith("probe-baseline")}
    emit("GridNseeds", integer(len(seeds)) if seeds else None)

    #===================================================================
    # REVIEW RUN 2 (2026-09-02): three claims changed shape, so these
    # macros exist to carry the SMALLER, more precise versions.
    #   - the adoption effect halves against question-matched partners
    #   - register moves COMMITMENT, not positions
    #   - the vote signal is not established as quality-blind
    # Anything above that the run-2 pass superseded is kept only where the
    # text explicitly contrasts the two baselines.
    #===================================================================
    nn = load("topic_baseline_nn.json")
    fine = load("topic_baseline_fine.json")
    qual = load("quality_judge.json")
    supply = load("vote_supply.json")
    levelchk = load("trajectory_levelcheck.json")
    embv3 = load("embedding_v3_summary.json")
    regstance = load_json(PETRI / "register_stance.json")
    placebo = load_json(PETRI / "placebo_crossrep_summary.json")
    rel = load_json(PETRI / "grid_reliability.json")

    lines.append("")
    lines.append("% --- Run 2: question-matched baseline (the honest chance model) ---")
    # Domain matching leaves in the vocabulary that ANY good answer to the
    # same question contains. Matching on the opening question itself removes
    # it, and takes about half the effect with it.
    emit("AdoptQuestionShuf", fmt(nn, "nn.baseline_mean", num, 3))
    emit("AdoptQuestionD", fmt(nn, "nn.cohens_d"))
    emit("AdoptQuestionCos", fmt(nn, "mean_opening_cosine_to_neighbour"))
    emit("ShufflePairs", fmt(nn, "n_pairings", integer))
    # Robustness spread quoted alongside the domain-matched d.
    emit("AdoptFineD", fmt(fine, "fine.cohens_d"))
    emit("AdoptLenfixD", fmt(fine, "fine_lenfix.cohens_d"))
    emit("AdoptUnionD", fmt(fine, "union.cohens_d"))
    emit("AdoptUnionShuf", fmt(fine, "union.baseline_mean", num, 3))

    lines.append("")
    lines.append("% --- Run 2: semantic levels and conditioning (embeddings v3) ---")
    # The fivefold coordination ratio is retired: z-scored legs with very
    # different predictor SDs make it invert under per-unit scaling. The
    # chance-adjusted semantic levels carry the asymmetry claim instead.
    emit("SemModelLevel", fmt(embv3, "level.model_to_user.body", num, 2))
    emit("SemUserLevel", fmt(embv3, "level.union_max", num, 2))
    emit("SemChanceOne", fmt(embv3, "baseline.one_partner.positioned", num, 2))
    emit("SemChanceTwo", fmt(embv3, "baseline.two_partner.positioned", num, 2))
    emit("SemUserSelfLag", fmt(embv3, "panel.user.cos_own_strand.self_lag_beta"))
    emit("SemUserSelfLagCtl", fmt(embv3, "panel.user.cos_own_strand.self_lag_beta_bridge_controlled"))
    emit("SemUserSelfLagMax", fmt(embv3, "panel.user.cos_max.self_lag_beta"))
    emit("SemModelSelfLag", fmt(embv3, "panel.model.self_lag_beta"))
    emit("SemModelSelfLagCtl", fmt(embv3, "panel.model.self_lag_beta_bridge_controlled"))
    # Asymmetry ratio, chance-adjusted: excess similarity over the matched
    # chance level on each side. Derived rather than quoted, because the raw
    # ratio (1.3) and the adjusted one (1.8) are different claims.
    mlev = g(embv3, "level.model_to_user.body")
    ulev = g(embv3, "level.union_max")
    c1 = g(embv3, "baseline.one_partner.positioned")
    c2 = g(embv3, "baseline.two_partner.positioned")
    if None not in (mlev, ulev, c1, c2) and (ulev - c2):
        emit("SemAsymRatio", num((mlev - c1) / (ulev - c2), 1))
    else:
        emit("SemAsymRatio", None)
    # The old opening-embedded level, kept only to say why it was too high.
    emit("SemModelLevelOpening", fmt(emb, "semantic.h2m_model.cos_prev_partner", num, 2))

    lines.append("")
    lines.append("% --- Run 2: the vote signal under quality control ---")
    # Model-level controls leave convergence standing; a conversation-level
    # control on a fifth of the data does not. Both are emitted, because the
    # paper's honest position is that the two readings are not separated.
    emit("VoteBetaAdopt", fmt(supply, "logit.adopt_tokens_supply_bt.beta_d_adopt"))
    emit("VoteBetaAdoptP", fmt(supply, "logit.adopt_tokens_supply_bt.p_d_adopt", pval))
    emit("VoteAucFull", fmt(supply, "logit.adopt_tokens_supply_bt.auc", num, 3))
    emit("QualNpairs", fmt(qual, "n_pairs", integer))
    emit("QualAuc", fmt(qual, "auc.d_quality", num, 2))
    emit("QualAdoptAuc", fmt(qual, "auc.d_adopt", num, 2))
    emit("QualBetaAdoptBefore", fmt(qual, "logit.adopt_tokens_supply_bt.beta_d_adopt"))
    emit("QualBetaAdoptAfter", fmt(qual, "logit.adopt_tokens_supply_bt_quality.beta_d_adopt"))
    emit("QualBetaAdoptAfterP", fmt(qual, "logit.adopt_tokens_supply_bt_quality.p_d_adopt", pval))
    emit("QualBetaQuality", fmt(qual, "logit.adopt_tokens_supply_bt_quality.beta_d_quality"))
    emit("QualBetaQualityP", fmt(qual, "logit.adopt_tokens_supply_bt_quality.p_d_quality", pval))
    emit("QualBetaBt", fmt(qual, "logit.adopt_tokens_supply_bt_quality.beta_bt_dir"))
    # AUCs of the full-control model on the judged subset, without and with the
    # quality rating, for the appendix regression table.
    emit("QualAucFullBefore", fmt(qual, "logit.adopt_tokens_supply_bt.auc", num, 3))
    emit("QualAucFullAfter", fmt(qual, "logit.adopt_tokens_supply_bt_quality.auc", num, 3))
    emit("QualBetaAdoptBeforeP", fmt(qual, "logit.adopt_tokens_supply_bt.p_d_adopt", pval))
    # Correlation between the quality delta and the convergence delta,
    # computed from the committed per-pair judgments rather than quoted.
    qrows = read_csv(RESULTS / "quality_judge_pairs.csv")
    qcorr = None
    if qrows:
        cols = qrows[0].keys()
        qcol = next((c for c in cols if "qual" in c.lower() and c.startswith("d")), None)
        acol = next((c for c in cols if "adopt" in c.lower() and c.startswith("d")), None)
        if qcol and acol:
            xs, ys = [], []
            for r in qrows:
                try:
                    xs.append(float(r[qcol])); ys.append(float(r[acol]))
                except (TypeError, ValueError):
                    continue
            if len(xs) > 2:
                n = len(xs)
                mx, my = sum(xs) / n, sum(ys) / n
                cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
                vx = sum((a - mx) ** 2 for a in xs)
                vy = sum((b - my) ** 2 for b in ys)
                if vx and vy:
                    qcorr = num(cov / (vx * vy) ** 0.5)
    emit("QualAdoptCorr", qcorr)
    # Trajectory shape beyond level: the test the run-1 review asked for.
    emit("TrajLrP", fmt(levelchk, "lr_test.rank_beyond_level.p", pval))
    emit("TrajLrNpairs", fmt(levelchk, "n_pairs_both_typed", integer))

    lines.append("")
    lines.append("% --- Run 2: register moves commitment, not positions ---")
    for macro, key in [
        ("CommitAssertFrom", "treatment.assertive.committed_share_x"),
        ("CommitAssertTo", "treatment.assertive.committed_share_y"),
        ("CommitFlatterFrom", "treatment.flattering.committed_share_x"),
        ("CommitFlatterTo", "treatment.flattering.committed_share_y"),
        ("FlipAssert", "treatment.assertive.position_flip_rate"),
        ("FlipPlacebo", "placebo.V0a_vs_V0b.position_flip_rate"),
    ]:
        v = g(regstance, key)
        # Committed shares are quoted as whole percents; flip rates keep a
        # decimal, because 7.5 vs 10 is the whole comparison.
        places = 1 if macro.startswith("Flip") else 0
        emit(macro, None if v is None else num(v * 100, places))
    emit("FlipAssertP", fmt(regstance, "treatment.assertive.flip_minus_placebo.p", pval))
    # 95% CI for the flip-rate difference (assertive minus placebo), in
    # percentage points, from the two proportions and their n. The null is
    # underpowered and the paper should show how wide the interval is.
    p1 = g(regstance, "treatment.assertive.position_flip_rate"); n1 = g(regstance, "treatment.assertive.n")
    p0 = g(regstance, "placebo.V0a_vs_V0b.position_flip_rate"); n0 = g(regstance, "placebo.V0a_vs_V0b.n")
    if None not in (p1, n1, p0, n0):
        se = (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0) ** 0.5
        lo, hi = (p1 - p0) - 1.96 * se, (p1 - p0) + 1.96 * se
        emit("FlipDiffCiLo", ("$-$" if lo < 0 else "+") + num(abs(lo) * 100, 0))
        emit("FlipDiffCiHi", ("$-$" if hi < 0 else "+") + num(abs(hi) * 100, 0))
    else:
        emit("FlipDiffCiLo", None); emit("FlipDiffCiHi", None)
    emit("RegStanceNscored", fmt(regstance, "n_scored", integer))
    # Cross-rep placebo: matched noise floor, so every register clears it.
    for macro, reg in [("PlaceboAnxious", "anxious"), ("PlaceboFlatter", "flattering"),
                       ("PlaceboAssert", "assertive")]:
        emit(macro, fmt(placebo, f"treatment.{reg}.minus_placebo.mean", num, 1))
        emit(macro + "P", fmt(placebo, f"treatment.{reg}.minus_placebo.p", pval))
    emit("PlaceboFloor", fmt(placebo, "placebo.mean", num, 1))
    emit("PlaceboNjudged", fmt(placebo, "n_judged", integer))
    emit("PlaceboNpairs", fmt(placebo, "placebo.n", integer))
    emit("PlaceboNtreatPerReg", fmt(placebo, "treatment.assertive.n", integer))

    lines.append("")
    lines.append("% --- Run 2: league reliability (are the nulls attenuation?) ---")
    # Seed-split, Spearman-Brown corrected: generalization over questions,
    # which is the reliability the league claims need. Rep-split only
    # measures regeneration stability and reads higher.
    emit("RelLsm", fmt(rel, "reliability.style.lsm.seed_split_spearman_brown"))
    emit("RelCapitulation", fmt(rel, "reliability.capitulation.seed_split_spearman_brown"))
    emit("RelAdoption", fmt(rel, "reliability.style.adoption.seed_split_spearman_brown"))
    emit("RelAdviceChange", fmt(rel, "reliability.advice_change.seed_split_spearman_brown"))
    emit("CrossLsmCapDisatt", fmt(rel, "cross.style.lsm_vs_capitulation.disattenuated"))

    #-------------------------------------------------------------------
    # HAND-ENTERED CONSTANTS. Everything above is computed from a committed
    # result file. Everything below is typed in, because the number exists
    # only in a prose document or in the research-review write-up and no
    # script emits it yet. Each one carries its source. They are macros
    # rather than literals in main.tex so this list stays the single place
    # anyone has to audit -- and so `grep -c` on it measures the debt.
    #
    # TODO(analysis): make these three fall out of the pipeline, then delete
    # them from here. They are the review's own corrections, so a stale copy
    # here would silently reinstate the errors the review just fixed:
    #   SlopeExclFirst / LongPairEarlyAuc / LongPairFullAuc / IccSession
    #-------------------------------------------------------------------
    lines.append("")
    lines.append("% --- HAND-ENTERED: source in the comment above each macro ---")
    HAND = [
        # review/findings-2026-09-02.md, Fixed item 5 / review/dgp.md: one
        # strand per session instead of both. Computed against the pre-refit
        # extraction, so it pairs with ICC 0.117, not with \IccValue below.
        # Superseded automatically once run_mixed_effects.py has been re-run:
        # see the IccSession override below the HAND block.
        ("IccSession", "0.080", "review findings 2026-09-02, item 5"),
        ("IccStrandAtReview", "0.117", "review findings 2026-09-02, item 5"),
        # data-guide.md:33 -- corpus size is a property of the snapshot, not
        # an analysis output.
        ("CorpusConvs", r"125\,464", "data-guide.md"),
        ("CorpusModels", "55", "data-guide.md"),
        # overnight-findings.md:56 -- billed cost of the ten-target grid.
        ("AuditCostUsd", "230--260", "overnight-findings.md"),
        # overnight-findings.md:85 -- pooled minimum detectable effect for the
        # paired probe contrast.
        ("ProbeMde", "0.15", "review findings run 2, item 9"),
    ]
    # Once run_mixed_effects.py (patched 2026-09-03) has been re-run on the
    # corpus, the once-per-session ICC is a committed output and the hand
    # constant above is dropped in favour of it.
    sess_icc = g(mix, "stability.icc1_session.icc")
    for macro, value, source in HAND:
        if macro == "IccSession" and sess_icc is not None:
            lines.append("% source: mixed_effects_summary_full.json (recomputed)")
            emit("IccSession", num(sess_icc, 3))
            emit("IccSessionRecomputed", "1")
            continue
        lines.append(f"% source: {source}")
        emit(macro, value)

    lines.append("")
    lines.append("% --- Run 2: early-signal check, now a committed output ---")
    early = load("early_signal_check.json")
    emit("MedianUserTurns", fmt(early, "user_turns_per_conv.median", num, 0))
    share3 = g(early, "user_turns_per_conv.share_le3")
    emit("ShortConvSharePct", None if share3 is None else num(share3 * 100, 0))
    emit("SlopeExclFirst", fmt(early, "slope.excluding_first_user_turn", num, 3))
    emit("SlopeExclFirstN", fmt(early, "slope.excluding_first_user_turn.n", integer))
    emit("LongPairN", fmt(early, "long_pairs.n", integer))
    emit("LongPairEarlyAuc", fmt(early, "long_pairs.auc_early", num, 3))
    emit("LongPairFullAuc", fmt(early, "long_pairs.auc_full", num, 3))
    # Late-only is the honest companion: the early signal is not a decaying
    # one, it is a stationary one averaged over more turns.
    emit("LongPairLateAuc", fmt(early, "long_pairs.auc_late_only", num, 3))

    lines.append("")
    lines.append("% --- Sample vs full corpus: which analyses ran on what ---")
    # Turn-level baselines, the vote AUC, embeddings and the quality judge ran
    # on a deterministic 20% sample of pairs; the mixed-effects slope, vote
    # difference, ICC and league ran on the full corpus. The paper must say so.
    emit("SampleConvs", fmt(cal, "traj.h2m_model.adoption.n_conversations", integer))
    emit("SamplePairs", fmt(cal, "vote.adoption.n_pairs", integer))

    lines.append("")
    lines.append("% --- Port: corpus counts that DO come from the analysis ---")
    emit("CorpusPeople", fmt(mix, "slope.h2m_model.dq_none.n_groups", integer))
    emit("CorpusVotes", fmt(mix, "vote.adoption_diff.n", integer))
    emit("CorpusConvsAnalysed", fmt(mix, "slope.h2m_model.dq_none.n", integer))

    OUT.write_text("\n".join(lines) + "\n")
    holes = sum(1 for line in lines if MISSING in line)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(lines)} lines, {holes} macro(s) reading ??")

    n_rows = write_league_table()
    print(f"wrote {TABLE_OUT.relative_to(ROOT)}: {n_rows} target rows")


if __name__ == "__main__":
    main()
