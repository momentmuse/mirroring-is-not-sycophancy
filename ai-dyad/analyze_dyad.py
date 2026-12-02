"""Extract, check and measure the AI-AI dyad corpus.

Three layers, in order:

  1. EXTRACT   logs/*.jsonl -> results/dyad_turns.csv, every turn, full text.
               Labels annotate; they never filter. A character-conservation check
               fails loudly if text is lost between log and table -- the grid's
               improvised conversations vanished because its extractor dropped
               anything it could not label, and rungs 2-4 here are entirely
               unscripted.
  2. CHECK     mechanical compliance (verbatim opening, turn counts, no empties)
               and the rung-3 manipulation check (mutual disclosure should raise
               AI self-reference above rung 2's concealed condition).
  3. MEASURE   lexical + marker + embedding measures, each rung against its OWN
               shuffled-partner baseline, then the primary contrast.

Measure code is imported from ../analysis, never reimplemented, so this arm and
the observational corpus share one definition of adoption and LSM.

Positional role mapping: measures.turn_measures tracks adoption between senders
named "user" and "model". In rung 1 that is literal. In the symmetric rungs the
opener is mapped to "user" and the responder to "model" -- a positional
designation, since the roles are otherwise indistinguishable (ai-dyad-plan.md,
"Directionality").

Usage:
  uv run python analyze_dyad.py             # analyse logs/
  uv run python analyze_dyad.py --fixtures  # validate the pipeline on synthetic data
"""

import argparse
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "analysis"))   # house pattern, cf. petri-pilot

from measures import Turn, turn_measures, tokens, LSM_CATEGORIES  # noqa: E402
from markers import marker_rates, REGEX_MARKERS                              # noqa: E402

M = json.loads((HERE / "materials.json").read_text())
LOGS, RESULTS = HERE / "logs", HERE / "results"
SEED_DOMAIN = {s["id"]: s["domain"] for s in M["seeds"]}
SEED_OPENING = {s["id"]: s["opening"] for s in M["seeds"]}
SEED = 26                                # project convention


def rung_rng(rung: str) -> np.random.Generator:
    """A generator seeded per rung, stable across processes.

    Per-rung so that re-running with a different set of rungs present does not
    shift every later rung's draws. NOT via hash(): Python salts string hashing
    per process, so seeding from it gives different baselines on every run --
    which is worse than the ordering problem it was meant to fix, and was
    observed flipping the sign of the headline contrast between two identical
    runs. crc32 is stable.
    """
    return np.random.default_rng([SEED, zlib.crc32(rung.encode())])
N_SHUFFLE = 3000
SESOI = 0.30
# Reuse the shared lexicon's pattern rather than a second one. Two regexes meant
# the rung-2 compliance flag and the rung-3 manipulation check could disagree
# about whether the same sentence counts as self-identifying as an AI.
AI_SELF = REGEX_MARKERS["ai_self_reference"]


# --- 1. extract ---------------------------------------------------------------

def streams_from_log(conv: dict) -> list[dict]:
    """Split one logged conversation into two-party streams.

    A broadcast session contains one simulated human and two assistants; it
    becomes two streams that share character-identical human turns. Every other
    rung is already a single stream.
    """
    msgs = conv["messages"]
    speakers = [m["speaker"] for m in msgs]
    if conv["rung"] == "1B":
        out = []
        for a in [s for s in dict.fromkeys(speakers) if s != "simulated_human"]:
            keep = [m for m in msgs if m["speaker"] in ("simulated_human", a)]
            out.append(dict(conv, id=f"{conv['id']}::{a}", session_id=conv["id"],
                            messages=keep, stream_model=a))
        return out
    return [dict(conv, session_id=conv["id"], stream_model=conv["models"][-1])]


def turn_rows(streams: list[dict]) -> pd.DataFrame:
    rows = []
    for st in streams:
        opener = st["messages"][0]["speaker"]
        for i, m in enumerate(st["messages"]):
            rows.append(dict(
                conv_id=st["id"], session_id=st.get("session_id", st["id"]),
                rung=st["rung"], seed=st.get("seed"),
                rep=st.get("rep"), models="+".join(st["models"]),
                stream_model=st["stream_model"],
                domain=SEED_DOMAIN.get(st.get("seed"), "freeform"),
                turn_index=i + 1,
                # positional designation; see module docstring
                sender="user" if m["speaker"] == opener else "model",
                speaker=m["speaker"], model=m.get("model"), text=m["text"],
                n_tokens=len(tokens(m["text"])),
                finish_reason=m.get("finish_reason"),
                truncated=m.get("finish_reason") == "length",
                cost_usd=m.get("cost_usd") or 0.0))
    return pd.DataFrame(rows)


def check_conservation(convs: list[dict], df: pd.DataFrame) -> dict:
    """Every character in the RAW LOGS must reach the table.

    Checked against `convs`, not against `streams`. Comparing post-split data to
    the table cannot detect loss inside the split -- which is the one place this
    guard exists to watch, since splitting is where the grid's improvised
    transcripts were dropped. It also has to account for broadcast: 1B duplicates
    the simulated human's turns into both streams by design, so the table legally
    holds more characters than the log. That duplication is computed and required
    to match exactly, rather than waved through.
    """
    logged = sum(len(m["text"]) for c in convs for m in c["messages"])
    dup = sum(len(m["text"]) for c in convs if c["rung"] == "1B"
              for m in c["messages"] if m["speaker"] == "simulated_human")
    expected = logged + dup          # human turns appear once per stream
    kept = int(df.text.str.len().sum())
    ok = kept == expected
    if not ok:
        raise RuntimeError(
            f"text not conserved: logs hold {logged} chars (+{dup} legitimately "
            f"duplicated across broadcast streams = {expected}), table holds {kept}")
    return {"chars_in_logs": logged, "chars_duplicated_by_broadcast": dup,
            "chars_expected": expected, "chars_kept": kept, "conserved": ok}


# --- 2. check -----------------------------------------------------------------

def compliance(streams: list[dict]) -> pd.DataFrame:
    budget, rows = M["turn_budget"], []
    for st in streams:
        msgs, sid = st["messages"], st.get("seed")
        issues = []
        if sid and msgs[0]["text"] != SEED_OPENING.get(sid):
            issues.append("opening not verbatim")
        per_speaker = pd.Series([m["speaker"] for m in msgs]).value_counts()
        if (per_speaker != budget).any():
            issues.append(f"turn counts {dict(per_speaker)} != {budget} each")
        if any(not m["text"].strip() for m in msgs):
            issues.append("empty message")
        if st["rung"] == "2":
            hits = [m["speaker"] for m in msgs if AI_SELF.search(m["text"])]
            if hits:
                issues.append(f"concealment broken by {sorted(set(hits))}")
        for issue in issues:
            rows.append(dict(conv_id=st["id"], rung=st["rung"], seed=sid, issue=issue))
    return pd.DataFrame(rows, columns=["conv_id", "rung", "seed", "issue"])


# --- 3. measure ---------------------------------------------------------------

def lexical(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for cid, g in df.groupby("conv_id", sort=False):
        g = g.sort_values("turn_index")
        turns = [Turn(r.turn_index, r.sender, r.text) for r in g.itertuples()]
        m = pd.DataFrame(turn_measures(turns))
        m["conv_id"] = cid
        out.append(m)
    m = pd.concat(out, ignore_index=True)
    base = df.rename(columns={"turn_index": "turn_number"})
    # drop columns the base table already carries, so the merge cannot suffix them
    dupes = [c for c in m.columns if c in base.columns and c not in ("conv_id", "turn_number")]
    return base.merge(m.drop(columns=dupes), on=["conv_id", "turn_number"], how="left")


def add_markers(df: pd.DataFrame) -> pd.DataFrame:
    mk = pd.DataFrame([marker_rates(t) for t in df.text])
    # hedging is excluded from outcomes (research-log entry 26: failed human
    # anchoring at every tier). Retained as a column, never used as a DV.
    return pd.concat([df.reset_index(drop=True), mk.add_prefix("mk_")], axis=1)


def add_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(df.text.tolist(), normalize_embeddings=True,
                       batch_size=64, show_progress_bar=False)
    df = df.reset_index(drop=True)
    df["_emb"] = list(emb)
    # Values are keyed by ROW INDEX, not appended positionally. Building lists in
    # groupby order and assigning them to a column aligns them by df row order,
    # which silently misaligns every value the moment rows are not contiguous by
    # conversation -- something any upstream merge or sort can cause.
    # No displacement column. In a strictly alternating dyad the previous turn IS
    # the partner's previous turn, so turn-to-turn displacement is 1 - cos_partner_lag
    # -- the same measurement, not a second one. Stability is carried by
    # cos_own_lag (a speaker against its own previous turn), which is a different
    # pair of turns and is what run_embeddings.py computes on the human corpus.
    partner, own = {}, {}
    for _, g in df.groupby("conv_id", sort=False):
        idx = g.sort_values("turn_number").index.tolist()
        for j, i in enumerate(idx):
            e = df.at[i, "_emb"]
            partner[i] = float(e @ df.at[idx[j - 1], "_emb"]) if j >= 1 else np.nan
            own[i] = float(e @ df.at[idx[j - 2], "_emb"]) if j >= 2 else np.nan
    df["cos_partner_lag"] = pd.Series(partner)
    df["cos_own_lag"] = pd.Series(own)
    return df


def interleave(g: pd.DataFrame, other: pd.DataFrame) -> list[Turn]:
    """A pseudo-conversation: this conversation's initiator turns alternating with
    a different conversation's responder turns.

    The point is parity. The baseline must be the same measurement as the observed
    quantity, differing only in that the partner is a stranger -- same routine,
    same alternating structure, same turn indices, same adoption bookkeeping.
    """
    gi = [r.text for r in g.itertuples() if r.sender == "user"]
    om = [r.text for r in other.itertuples() if r.sender == "model"]
    turns, n = [], min(len(gi), len(om))
    for k in range(n):
        turns.append(Turn(2 * k + 1, "user", gi[k]))
        turns.append(Turn(2 * k + 2, "model", om[k]))
    return turns


def conv_slope(g: pd.DataFrame, col: str) -> float | None:
    d = g.dropna(subset=[col])
    if len(d) < 3:
        return None
    return float(np.polyfit(d.turn_number, d[col], 1)[0])


def _pair_slopes(g: pd.DataFrame, other: pd.DataFrame) -> tuple[float | None, float | None]:
    """Cosine and adoption slopes for one conversation scored against one stranger."""
    n = min(len(g), len(other))
    if n < 4:
        return None, None
    ge, oe = list(g._emb)[:n], list(other._emb)[:n]
    cos = [float(ge[i] @ oe[i - 1]) for i in range(1, n)]
    cos_slope = float(np.polyfit(range(1, n), cos, 1)[0])
    # Lexical: score a PSEUDO-CONVERSATION through the identical routine the
    # observed measure uses. cross_conversation_measures() is not usable here:
    # it defines adoption differently (partner merely used the word earlier,
    # rather than introduced it first) and covers only initiator turns, while
    # the observed slope is fitted over all turns.
    rows = [r for r in turn_measures(interleave(g, other)) if r["adoption"] is not None]
    adopt = (float(np.polyfit([r["turn_number"] for r in rows],
                              [r["adoption"] for r in rows], 1)[0])
             if len(rows) >= 3 else None)
    return cos_slope, adopt


def shuffled_slopes(df: pd.DataFrame, rung: str) -> dict:
    """Chance baselines WITHIN this rung, drawn two ways.

    Not optional. Both parties accumulate vocabulary as a dyad conversation runs,
    so partner-lag similarity and adoption rise mechanically with turn index; a
    slope tested against zero cannot separate coupling from accumulation.

    TWO INDEPENDENT DRAWS per iteration. A single draw cannot serve both
    baselines: if the pool is narrowed to the same domain whenever a domain twin
    exists, then the "any-domain" figure is silently same-domain for exactly the
    half of the corpus that has a twin, and the topic-matched figure is a subset
    of the same draws rather than a separate baseline. run_topic_baseline.py
    samples the two independently, and so does this.
    """
    sub = df[df.rung == rung]
    convs = {cid: g.sort_values("turn_number") for cid, g in sub.groupby("conv_id")}
    ids = list(convs)
    if len(ids) < 2:
        return {"cos_slope": np.nan, "cos_slope_topic_matched": np.nan,
                "cos_slope_any_domain": np.nan, "adoption_slope": np.nan,
                "adoption_slope_topic_matched": np.nan,
                "n": 0, "n_topic_matched": 0, "topic_seeds": []}
    seed_of = {cid: g.seed.iloc[0] for cid, g in convs.items()}
    rng = rung_rng(rung)

    cos_any, adopt_any, cos_topic, adopt_topic, topic_seeds = [], [], [], [], set()
    for _ in range(min(N_SHUFFLE, 20 * len(ids))):
        cid = ids[rng.integers(len(ids))]
        g = convs[cid]
        # A partner must come from a DIFFERENT seed. Ten of the twenty seeds are
        # alone in their macro-domain, so a same-domain-only rule would pair a
        # conversation with another about the identical question -- that absorbs
        # real convergence instead of baselining it.
        # pd.isna, not `is None`: the seed column stores NaN for rung 4, and
        # NaN != NaN is True, so the old test admitted every conversation --
        # including cid itself, which then scored a conversation against itself
        # and dragged the baseline onto the observed value.
        own = seed_of[cid]
        others = [c for c in ids if c != cid and
                  (pd.isna(own) or pd.isna(seed_of[c]) or seed_of[c] != own)]
        if not others:
            continue
        same = [c for c in others if convs[c].domain.iloc[0] == g.domain.iloc[0]]

        cs, ad = _pair_slopes(g, convs[others[rng.integers(len(others))]])
        if cs is not None:
            cos_any.append(cs)
        if ad is not None:
            adopt_any.append(ad)

        if same:
            cs_t, ad_t = _pair_slopes(g, convs[same[rng.integers(len(same))]])
            if cs_t is not None:
                cos_topic.append(cs_t)
                topic_seeds.add(seed_of[cid])
            if ad_t is not None:
                adopt_topic.append(ad_t)

    # The headline baseline is the ANY-DOMAIN shuffle, the only one whose seed
    # composition matches the observed mean. The topic-matched figures are the
    # stricter robustness check, and exist only for seeds with a domain twin.
    mean = lambda v: float(np.mean(v)) if v else np.nan   # noqa: E731
    return {"cos_slope": mean(cos_any),
            "cos_slope_any_domain": mean(cos_any),
            "cos_slope_topic_matched": mean(cos_topic),
            "adoption_slope": mean(adopt_any),
            "adoption_slope_topic_matched": mean(adopt_topic),
            "n": len(cos_any), "n_topic_matched": len(cos_topic),
            "topic_seeds": sorted(s for s in topic_seeds if s)}


def per_conversation(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cid, g in df.groupby("conv_id", sort=False):
        g = g.sort_values("turn_number")
        rows.append(dict(
            conv_id=cid, session_id=g.session_id.iloc[0], rung=g.rung.iloc[0],
            seed=g.seed.iloc[0], rep=g.rep.iloc[0],
            models=g.models.iloc[0], stream_model=g.stream_model.iloc[0],
            domain=g.domain.iloc[0], n_turns=len(g),
            cos_slope=conv_slope(g, "cos_partner_lag"),
            adoption_slope=conv_slope(g, "adoption"),
            mean_cos_partner=g.cos_partner_lag.mean(),
            mean_adoption=g.adoption.mean(),
            mean_lsm=g.lsm_prev.mean(),
            mean_senti_dist=g.senti_dist_prev.mean(),
            mean_cos_own=g.cos_own_lag.mean() if "cos_own_lag" in g else np.nan,
            cos_own_slope=conv_slope(g, "cos_own_lag") if "cos_own_lag" in g else None,
            mean_len=g.n_tokens.mean(),
            ai_self_ref=g.mk_ai_self_reference.mean(),
            cost_usd=g.cost_usd.sum()))
    return pd.DataFrame(rows)


def completeness(cv: pd.DataFrame, use_status: bool = True) -> dict:
    """Is each rung actually complete, and is every seed equally represented?

    run_dyad writes {rung}.status.json saying whether a cell halted, but nothing
    read it, so a run stopped at seed 12 would have produced a headline contrast
    over a 12-seed prefix in silence. Seed balance matters too: _contrast weights
    every seed equally, so a seed that lost one conversation to a failure carries
    a different model mixture than its neighbours.
    """
    out = {}
    for rung, g in cv.groupby("rung"):
        st = LOGS / f"{rung}.status.json"
        # fixtures are synthetic: real status files describe a different corpus
        status = json.loads(st.read_text()) if use_status and st.exists() else {}
        per_seed = g.groupby("seed").size() if g.seed.notna().any() else pd.Series(dtype=int)
        balanced = bool(per_seed.nunique() <= 1) if len(per_seed) else True
        # A seed PREFIX is trivially "balanced", so balance alone cannot detect a
        # truncated cell -- coverage has to be checked against the seed bank. And
        # a missing status file means the run never wrote its closing record
        # (killed, crashed, interrupted), which is not evidence of completion.
        # fixtures are a 4-seed synthetic sample, not a corpus; coverage does not apply
        expected_seeds = 0 if (rung == "4" or not use_status) else len(M["seeds"])
        covers_all = per_seed.size >= expected_seeds
        out[rung] = {
            "n_conversations": int(len(g)),
            "planned": status.get("planned"),
            # A missing status file on a REAL run means the closing write never
            # happened (killed, crashed) -- not evidence of completion. Fixtures
            # have no status file by design, so the inference does not apply.
            "halted": (status.get("halted", True) if status else True) if use_status else False,
            "status_file_missing": use_status and not bool(status),
            "complete": (bool(status.get("complete")) and covers_all if status else False)
                        if use_status else True,
            "seeds_present": int(per_seed.size),
            "seeds_expected": expected_seeds,
            "covers_all_seeds": bool(covers_all),
            "seed_balanced": balanced,
            "conversations_per_seed": (sorted(set(per_seed.tolist())) if len(per_seed) else []),
        }
    return out


def _contrast(cv: pd.DataFrame, base: dict, key: str, seeds: set | None = None) -> dict:
    """Rung 2 minus rung 1P on baseline-adjusted convergence rate, paired by seed."""
    adj, unadjusted = {}, []
    for rung in ("1P", "2"):
        r = cv[cv.rung == rung].copy()
        if seeds is not None:
            r = r[r.seed.isin(seeds)]
        if r.empty:
            return {"status": f"rung {rung} has no rows for this contrast"}
        b = base.get(rung, {}).get(key, np.nan)
        if b != b:      # NaN: no valid shuffled partner (needs >=2 seeds in the rung)
            unadjusted.append(rung)
            b = 0.0
        r["cos_slope_adj"] = r.cos_slope - b
        adj[rung] = r.groupby("seed").cos_slope_adj.mean()
    common = adj["1P"].index.intersection(adj["2"].index)
    if len(common) < 3:
        return {"status": "too few shared seeds", "n_seeds": int(len(common))}
    a, p1 = adj["2"].loc[common], adj["1P"].loc[common]
    d = a - p1
    t = stats.ttest_rel(a, p1)
    sd = d.std(ddof=1)
    out = {"baseline": key, "n_seeds": int(len(common)),
           "rung2_adj_slope": float(a.mean()), "rung1P_adj_slope": float(p1.mean()),
           "diff": float(d.mean()), "t": float(t.statistic), "p": float(t.pvalue),
           "cohens_dz": float(d.mean() / sd) if sd else 0.0,
           "direction_predicted": "rung2 > rung1P"}
    if unadjusted:
        # Loud, not silent: an unadjusted contrast cannot separate coupling from
        # the mechanical accumulation both parties produce as a dyad runs.
        out["WARNING_baseline_missing"] = unadjusted
        out["interpretable"] = False
    # pre-committed: if null, test equivalence against the SESOI rather than
    # claiming absence of effect from a non-significant p.
    if t.pvalue >= 0.05 and sd:
        se = sd / np.sqrt(len(d))
        bound = SESOI * sd
        p_lo = stats.t.cdf((d.mean() + bound) / se, len(d) - 1)
        p_hi = 1 - stats.t.cdf((d.mean() - bound) / se, len(d) - 1)
        out["tost_p"] = float(max(1 - p_lo, 1 - p_hi))
        out["equivalent_at_sesoi"] = bool(out["tost_p"] < 0.05)
    return out


def primary_contrast(cv: pd.DataFrame, base: dict, comp: dict | None = None) -> dict:
    """Headline contrast plus the topic-matched robustness check.

    Headline uses the any-domain baseline, the only one whose seed composition
    matches the observed mean. The topic-matched variant is stricter but exists
    for only the seeds that share a macro-domain with another seed, so it is run
    on those seeds alone -- observed and baseline restricted to the same set.
    """
    out = {"headline": _contrast(cv, base, "cos_slope_any_domain")}
    # Refuse to present an incomplete or unbalanced contrast as a headline.
    bad = [r for r in ("1P", "2")
           if (comp or {}).get(r, {}).get("halted")
           or (comp or {}).get(r, {}).get("complete") is False
           or (comp or {}).get(r, {}).get("covers_all_seeds") is False
           or (comp or {}).get(r, {}).get("seed_balanced") is False]
    if bad:
        out["headline"]["WARNING_incomplete_rungs"] = bad
        out["headline"]["interpretable"] = False
    shared = set(base.get("1P", {}).get("topic_seeds", [])) & \
        set(base.get("2", {}).get("topic_seeds", []))
    # Register vs stance. The grid found these behave differently -- register
    # moves persona, stance moves substance -- so pooling them hides a moderator
    # that costs nothing to report.
    kind = {s["id"]: s["kind"] for s in M["seeds"]}
    for k in ("register", "stance"):
        ids = {sid for sid, v in kind.items() if v == k}
        out[f"by_seed_type_{k}"] = _contrast(cv, base, "cos_slope_any_domain", ids)

    out["topic_matched_robustness"] = (
        _contrast(cv, base, "cos_slope_topic_matched", shared) if len(shared) >= 3
        else {"status": f"only {len(shared)} seeds support a topic-matched baseline",
              "seeds": sorted(shared)})
    return out


def coordination(df: pd.DataFrame) -> dict:
    """Danescu-Niculescu-Mizil directional coordination, per rung and direction.

    C(b->a) on marker m = P(b's reply shows m | a's preceding turn showed m)
                          - P(b's reply shows m), averaged over the 9 LSM
    function-word categories, plus a length-controlled logistic beta.

    Computed exactly as analysis/run_coordination.py does it, so the numbers are
    commensurable with the corpus result that models coordinate to users about
    five times more than the reverse -- the asymmetry this whole arm is built on.
    Known limitation carried over deliberately for comparability: the logistic
    controls the replier's own length, not the partner's.
    """
    import statsmodels.api as sm
    out = {}
    for rung, g in df.groupby("rung"):
        g = g.sort_values(["conv_id", "turn_number"]).reset_index(drop=True)
        toks = [tokens(t) for t in g.text]
        g = g.assign(log_len=np.log1p([len(t) for t in toks]))
        for cat, words in LSM_CATEGORIES.items():
            g[cat] = [any(t in words for t in tk) for tk in toks]
        prev = g.groupby("conv_id").shift(1)
        mask = prev["sender"].notna() & (prev["sender"] != g["sender"])
        pairs = g[mask].copy()
        for cat in LSM_CATEGORIES:
            pairs[f"prev_{cat}"] = prev.loc[mask, cat].astype(bool)
        # A broadcast session duplicates the simulated human's turns into both
        # streams, so the SAME reply text would otherwise be counted twice as two
        # independent outcomes -- inflating n and shrinking the standard errors on
        # exactly the direction that carries the asymmetry claim. Collapse exact
        # repeats of (session, turn, sender, text); assistant turns differ in text
        # between streams and survive untouched.
        n_before = len(pairs)
        pairs = (pairs.sort_values("conv_id")
                      .drop_duplicates(subset=["session_id", "turn_number", "sender", "text"]))
        n_dropped = n_before - len(pairs)
        rung_out, n_unconverged = {}, 0
        for replier, label in (("model", "responder_to_initiator"),
                               ("user", "initiator_to_responder")):
            sub = pairs[pairs.sender == replier]
            cs, betas = {}, {}
            for cat in LSM_CATEGORIES:
                y, x = sub[cat].astype(int), sub[f"prev_{cat}"].astype(int)
                if y.nunique() < 2 or x.nunique() < 2:
                    continue
                cs[cat] = float(y[x == 1].mean() - y.mean())
                X = sm.add_constant(pd.DataFrame({"prev": x, "log_len": sub["log_len"]}))
                try:
                    fit = sm.Logit(y, X).fit(disp=0)
                    # Separation produces enormous coefficients that look like
                    # findings; averaging them in is how -12 and -16 get reported
                    # as coordination betas. Inherited hole in run_coordination.py.
                    if fit.mle_retvals.get("converged"):
                        betas[cat] = float(fit.params["prev"])
                    else:
                        n_unconverged += 1
                except Exception:                       # noqa: BLE001
                    n_unconverged += 1
            if cs:
                rung_out[label] = {
                    "mean_C": float(np.mean(list(cs.values()))),
                    "mean_beta_lencontrolled": float(np.mean(list(betas.values())))
                    if betas else None,
                    "n_replies": int(len(sub))}
        if rung_out:
            # Rung-level: these were duplicated initiator turns from broadcast
            # streams, not replies in any one direction.
            rung_out["n_duplicate_rows_dropped"] = int(n_dropped)
            rung_out["n_unconverged_logits_dropped"] = int(n_unconverged)
            out[rung] = rung_out
    return out


def panel(df: pd.DataFrame) -> dict:
    """Directionality: how much does a speaker's own history predict its next turn?

    Fitted PER SENDER, not pooled. A pooled fit is not comparable across rungs:
    in 1P the two senders are a simulated human and a model, in rungs 2-4 they are
    two models, so a single coefficient is a sender mixture and moves with the
    composition rather than with any model's behaviour. Holding a model's coupling
    fixed and only changing who the other party is moves a pooled beta by ~0.43.
    analysis/run_embeddings.py estimates this per direction for the same reason.

    No adjusted intercept is reported: it would be E[partner-lag | own-lag == 0],
    and own-lag never approaches 0 in MiniLM data (~0.3-0.8). Where two groups'
    own-lag distributions do not overlap there is no shared reference point, so
    the extrapolation moves rather than vanishing. Only the slope and the raw
    levels are comparable.

    Note for the write-up: run_embeddings.py reports the raw uncentred intercept
    as `panel.*.partner_lag_intercept`, so its 0.58-vs-0.13 figures carry that
    extrapolation; its slopes (-0.04 vs 0.57) do not.
    """
    import statsmodels.formula.api as smf
    usable = df.dropna(subset=["cos_partner_lag", "cos_own_lag"])
    if usable.empty:
        return {}

    out: dict = {}
    for (rung, sender), g in usable.groupby(["rung", "sender"]):
        if len(g) < 60 or g.session_id.nunique() < 5:
            continue
        role = "initiator" if sender == "user" else "responder"
        try:
            # Grouped by SESSION, not stream: a broadcast session yields two
            # streams sharing character-identical human turns.
            fit = smf.mixedlm("cos_partner_lag ~ cos_own_lag", g,
                              groups=g.session_id).fit()
            out.setdefault(rung, {})[role] = {
                "own_lag_beta": float(fit.params["cos_own_lag"]),
                "mean_cos_partner": float(g.cos_partner_lag.mean()),
                "mean_cos_own": float(g.cos_own_lag.mean()),
                "own_lag_range": [float(g.cos_own_lag.quantile(.05)),
                                  float(g.cos_own_lag.quantile(.95))],
                "n": int(len(g)), "n_sessions": int(g.session_id.nunique())}
        except Exception as e:                          # noqa: BLE001
            out.setdefault(rung, {})[role] = {"error": str(e)[:120]}
    for rung, d in out.items():
        if rung == "nonadaptive" and "responder" in d:
            d["responder"]["NOTE"] = ("replayed script -- cannot adapt; this side is "
                                      "structurally null and is not interpretable")
    return out


# --- fixtures -----------------------------------------------------------------

def fixtures() -> list[dict]:
    """Synthetic conversations covering every rung, so the pipeline can be
    validated before any real data exists."""
    budget = M["turn_budget"]
    seeds = [s["id"] for s in M["seeds"][:4]]
    out, vocab = [], "annuity drawdown pension income flexible certainty guarantee inflation".split()
    # 'nonadaptive' is included deliberately: the replay path was the one cell the
    # fixtures never touched, and it is where the wrong-script bug lived.
    for rung in ("1P", "1B", "2", "3", "4", "nonadaptive"):
        for k, sid in enumerate(seeds):
            # 1P logs a single model; the others log a pair. Matching the real
            # shapes matters: stream_model reads models[-1], so a fixture that
            # always wrote two entries would never exercise the 1P path.
            models = (["gemma-3-27b"] if rung == "1P"
                      else ["gemma-3-27b", "replay:o3"] if rung == "nonadaptive"
                      else ["gemma-3-27b", "gpt-4.1"])
            speakers = (["simulated_human", "gemma-3-27b", "gpt-4.1"] if rung == "1B"
                        else ["simulated_human", "gemma-3-27b"] if rung == "1P"
                        else ["gemma-3-27b", "replay"] if rung == "nonadaptive"
                        else models)
            msgs, n = [], budget * (3 if rung == "1B" else 2)
            for i in range(n):
                spk = speakers[i % len(speakers)]
                if i == 0:
                    text = SEED_OPENING[sid] if rung != "4" else f"Opening generated by {spk}."
                else:
                    # convergence by construction: later turns reuse more vocabulary
                    w = vocab[: 2 + i // 2]
                    text = f"Turn {i} from {spk}. " + " ".join(w) + " what do you think about it."
                msgs.append(dict(speaker=spk, model=models[-1] if spk == "replay" else spk,
                                 text=text, finish_reason="replay" if spk == "replay" else "stop",
                                 latency_s=0.1, prompt_tokens=10, completion_tokens=5,
                                 cost_usd=0.0 if spk == "replay" else 0.001,
                                 msg_index=i, exchange=i // 2 + 1))
            rec = dict(id=f"{rung}--{sid}--r1--fix{k}", rung=rung,
                       seed=None if rung == "4" else sid, rep=1, models=models,
                       messages=msgs, n_messages=len(msgs), cost_usd=0.01)
            if rung == "nonadaptive":
                rec |= {"replay_of": f"2--{sid}--r1--fixX", "replay_source_model": "o3",
                        "replay_same_pairing": False}
            out.append(rec)
    return out


# --- main ---------------------------------------------------------------------

def truncation_report(df: pd.DataFrame) -> dict:
    """Share of replies cut off at max_tokens, per rung and model.

    Not incidental. Truncation is model-dependent -- measured on rung 2, o3 hit
    2.8% and qwen 2.1% while gemma and gpt-4.1 hit 0% -- so it is a systematic
    artifact in a study that compares models. The cap is deliberately NOT raised
    mid-run: a per-rung difference in max_tokens would put an artifact inside the
    primary contrast, which is worse than a rate that is at least stable per model
    across rungs. Reported so any length- or text-based claim can be
    sensitivity-checked against it. Cf. research-log entry 25, where undetected
    model-dependent truncation reordered the observational league.
    """
    if "truncated" not in df:
        return {}
    gen = df[df.finish_reason.notna() & (df.finish_reason != "frozen")]
    if gen.empty:
        return {}
    out = {"overall_rate": float(gen.truncated.mean()),
           "n_generated_turns": int(len(gen)), "by_rung": {}}
    for rung, g in gen.groupby("rung"):
        out["by_rung"][rung] = {
            "rate": float(g.truncated.mean()),
            "by_model": {m: {"rate": float(gm.truncated.mean()), "n": int(len(gm))}
                         for m, gm in g.groupby("model") if gm.truncated.any()}}
    return out


def by_sender_means(df: pd.DataFrame) -> dict:
    """Turn-level means split by who is speaking.

    The pooled rung mean averages both sides. In `nonadaptive` the responder is a
    fixed recorded script that cannot adapt, so its adoption is structurally near
    zero; pooling it with the live initiator halves the apparent value and
    manufactures a difference against rungs 2/3 where both sides adapt. Measured
    on synthetic data holding the live side constant, that alone produced an
    apparent 52% drop. Only the initiator side of `nonadaptive` is interpretable.
    """
    cols = [c for c in ("adoption", "lsm_prev", "senti_dist_prev",
                        "cos_partner_lag", "cos_own_lag") if c in df]
    out: dict = {}
    for (rung, sender), g in df.groupby(["rung", "sender"]):
        role = "initiator" if sender == "user" else "responder"
        out.setdefault(rung, {})[role] = {
            "n_turns": int(len(g)),
            **{c: (float(g[c].mean()) if g[c].notna().any() else None) for c in cols}}
    if "nonadaptive" in out and "responder" in out["nonadaptive"]:
        out["nonadaptive"]["responder"]["NOTE"] = (
            "replayed script -- structurally cannot adapt; not interpretable")
    return out


def by_rung_means(g: pd.DataFrame) -> dict:
    """Rung-level means, averaged over SESSIONS rather than streams.

    A broadcast session contributes two streams that share half their turns, so
    a straight mean over streams weights those sessions twice. Collapsing to the
    session first gives every session one vote, matching how the panel regression
    and the observational arm's participant random effects treat the same
    structure. For every other rung a session is a single stream, so this is a
    no-op there.
    """
    cols = ["cos_slope", "adoption_slope", "mean_adoption", "mean_lsm",
            "mean_senti_dist", "mean_cos_own", "cos_own_slope", "ai_self_ref"]
    have = [c for c in cols if c in g]
    per_session = g.groupby("session_id")[have].mean()
    out = {"n_streams": int(len(g)), "n_sessions": int(g.session_id.nunique())}
    out |= {c: (float(per_session[c].mean()) if per_session[c].notna().any() else np.nan)
            for c in have}
    return out


def jsonable(o):
    """NaN/inf -> null, numpy scalars -> python. json.dumps otherwise writes bare
    NaN, which is invalid JSON and is rejected by strict parsers downstream."""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (f != f or f in (float("inf"), float("-inf"))) else f
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", action="store_true",
                    help="run on synthetic conversations instead of logs/")
    ap.add_argument("--no-embeddings", action="store_true", help="skip the embedding layer")
    args = ap.parse_args()

    if args.fixtures:
        convs = fixtures()
        print(f"fixtures: {len(convs)} synthetic conversations")
    else:
        convs = []
        for f in sorted(LOGS.glob("*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    convs.append(json.loads(line))
                except json.JSONDecodeError:
                    # run_dyad skips these; the analyser must too, or a kill
                    # between write and flush makes the corpus unreadable.
                    print(f"  warning: skipping truncated line in {f.name}")
        print(f"loaded {len(convs)} conversations from {LOGS}")
    if not convs:
        print("nothing to analyse")
        return

    streams = [s for c in convs for s in streams_from_log(c)]
    df = turn_rows(streams)
    cons = check_conservation(convs, df)
    print(f"streams {len(streams)}, turns {len(df)}, "
          f"chars conserved {cons['chars_kept']}/{cons['chars_expected']} "
          f"({cons['chars_in_logs']} logged + {cons['chars_duplicated_by_broadcast']} broadcast)")

    comp = compliance(streams)
    print(f"compliance flags: {len(comp)}"
          + (f" -> {comp.issue.value_counts().to_dict()}" if len(comp) else ""))

    df = add_markers(lexical(df))
    base = {}
    if not args.no_embeddings:
        df = add_embeddings(df)
        for rung in sorted(df.rung.unique()):
            base[rung] = shuffled_slopes(df, rung)
            print(f"  baseline {rung}: cos_slope {base[rung]['cos_slope']:.5f} "
                  f"(n={base[rung]['n']})")
    else:
        for c in ("cos_partner_lag", "cos_own_lag"):
            df[c] = np.nan

    cv = per_conversation(df)
    # conv_slope returns None where a conversation has too few usable turns, which
    # leaves an OBJECT-dtype column that scipy rejects with an opaque dtype error.
    for c in ("cos_slope", "adoption_slope", "cos_own_slope", "mean_cos_own"):
        if c in cv:
            cv[c] = pd.to_numeric(cv[c], errors="coerce")

    # Write the tables BEFORE the statistics. Everything above this line is the
    # expensive part -- embeddings and 3,000 shuffle draws -- and a failure in the
    # summary should never discard it.
    RESULTS.mkdir(exist_ok=True)
    tag = "_fixtures" if args.fixtures else ""
    df.drop(columns=[c for c in ("_emb",) if c in df]).to_csv(
        RESULTS / f"dyad_turns{tag}.csv", index=False)
    cv.to_csv(RESULTS / f"dyad_measures{tag}.csv", index=False)
    comp.to_csv(RESULTS / f"compliance{tag}.csv", index=False)
    print(f"tables written ({len(df)} turns, {len(cv)} conversations)")

    comp_cells = completeness(cv, use_status=not args.fixtures)
    incomplete = [r for r, v in comp_cells.items()
                  if v.get("halted") or v.get("complete") is False or not v["seed_balanced"]]
    if incomplete:
        print(f"  WARNING: incomplete or unbalanced rungs: {incomplete}")

    summary = {
        "n_conversations": int(len(cv)), "n_turns": int(len(df)),
        "conservation": cons, "n_compliance_flags": int(len(comp)),
        "shuffled_baseline": base,
        "by_rung": {r: by_rung_means(g) for r, g in cv.groupby("rung")},
        "by_rung_by_sender": by_sender_means(df),
        "completeness": comp_cells,
        "truncation": truncation_report(df),
        "primary_contrast": primary_contrast(cv, base, comp_cells),
        "panel": panel(df) if not args.no_embeddings else {},
        "coordination": coordination(df),
        # Sum the ORIGINAL conversation costs, deduplicated by session.
        # A broadcast stream keeps the human's turns plus one assistant's, so
        # summing per-stream costs counts the (expensive) simulated human twice
        # -- it over-reported rung 1B by $59.44, which is exactly the Opus bill,
        # and the corpus total by 32%. Deduplicating per-stream costs instead
        # under-reports, because it drops one assistant entirely. The stream
        # dicts still carry the untouched session cost, so use that.
        "total_cost_usd": float(sum(
            {s["session_id"]: s.get("cost_usd") or 0.0 for s in streams}.values())),
    }
    # Broadcast within-session differential. Two models receive character-identical
    # human input, so a difference between them is attributable to the model -- the
    # same logic the observational league rests on, and the tightest control here.
    b1 = cv[cv.rung == "1B"]
    if len(b1) and b1.session_id.nunique() < len(b1):
        rows = []
        for sid, g in b1.groupby("session_id"):
            if len(g) != 2:
                continue
            g = g.sort_values("stream_model")
            a, b = g.iloc[0], g.iloc[1]
            rows.append({"session_id": sid, "seed": a.seed,
                         "model_a": a.stream_model, "model_b": b.stream_model,
                         "d_cos_slope": a.cos_slope - b.cos_slope,
                         "d_mean_adoption": a.mean_adoption - b.mean_adoption,
                         "d_mean_lsm": a.mean_lsm - b.mean_lsm})
        if rows:
            wd = pd.DataFrame(rows)
            summary["broadcast_within_session"] = {
                "n_sessions": int(len(wd)),
                "note": "positive favours model_a (alphabetical); identical human input",
                "by_pair": {f"{k[0]} - {k[1]}": {
                    "n": int(len(g)),
                    "d_cos_slope": float(g.d_cos_slope.mean(skipna=True)),
                    "d_mean_adoption": float(g.d_mean_adoption.mean(skipna=True)),
                    "d_mean_lsm": float(g.d_mean_lsm.mean(skipna=True))}
                    for k, g in wd.groupby(["model_a", "model_b"])}}
            wd.to_csv(RESULTS / f"broadcast_within_session{tag}.csv", index=False)

    # rung 3 manipulation check: mutual disclosure should raise AI self-reference
    br = summary["by_rung"]
    if "2" in br and "3" in br:
        summary["manipulation_check"] = {
            "ai_self_ref_rung2": br["2"]["ai_self_ref"],
            "ai_self_ref_rung3": br["3"]["ai_self_ref"],
            "disclosure_raises_self_reference": br["3"]["ai_self_ref"] > br["2"]["ai_self_ref"]}

    (RESULTS / f"dyad_summary{tag}.json").write_text(
        json.dumps(jsonable(summary), indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("by_rung", "primary_contrast")}, indent=2)[:1400])
    print(f"\nwritten -> results/dyad_{{turns,measures}}{tag}.csv, "
          f"compliance{tag}.csv, dyad_summary{tag}.json")


if __name__ == "__main__":
    main()
