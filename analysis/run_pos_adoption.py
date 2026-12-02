"""Step-0 upgrade: adoption split by part of speech, plus the Yakura LLM-word index.

Nouns are referentially necessary (the user has to say "the i10" to keep talking about
the car); adjectives/adverbs/verbs are more of a stylistic choice. If adoption were
purely referential necessity, the noun share would dominate and the stylistic share
would sit at baseline. The Yakura index tracks LLM-characteristic vocabulary
(Yakura et al., "Empirical evidence of LLM's influence on human communication")
in user turns as a face-valid uptake measure.

Runs on the 20% sample. Output: results/pos_adoption_summary.json,
results/pos_adoption_turns.parquet
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import spacy
from scipy import stats

from measures import content_tokens, tokens
from run_calibration import conversations, load_turns

RESULTS = Path("results")
STYLE_POS = {"ADJ", "ADV", "VERB"}

YAKURA_WORDS = {
    "delve", "delves", "delving", "realm", "realms", "meticulous", "meticulously",
    "intricate", "intricacies", "pivotal", "showcase", "showcases", "showcasing",
    "underscore", "underscores", "underscoring", "tapestry", "foster", "fostering",
    "leverage", "leveraging", "elevate", "elevates", "nuanced", "multifaceted",
    "commendable", "boast", "boasts", "boasting", "seamless", "seamlessly", "robust",
    "holistic", "testament", "landscape", "navigate", "navigating", "insightful",
    "streamline", "spearhead", "unwavering", "vibrant", "embark", "embarking",
}


def main() -> None:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])
    df = load_turns("sample")

    rows = []
    conv_list = list(conversations(df))
    for ci, (aid, g) in enumerate(conv_list):
        if ci % 2000 == 0:
            print(f"  {ci}/{len(conv_list)} conversations", flush=True)
        texts = [str(r.text)[:4000] for r in g.itertuples()]
        docs = list(nlp.pipe(texts, batch_size=64))
        seen = {"user": set(), "model": set()}
        introduced_by = {}
        for (r, doc) in zip(g.itertuples(), docs):
            toks = tokens(r.text)
            ct = content_tokens(toks)
            pos_map = {}
            for t in doc:
                w = t.text.lower()
                if w in ct and w not in pos_map:
                    pos_map[w] = t.pos_
            other = "model" if r.sender == "user" else "user"
            adopted = {w for w in ct if introduced_by.get(w) == other and w not in seen[r.sender]}
            n_noun = sum(1 for w in adopted if pos_map.get(w) in ("NOUN", "PROPN"))
            n_style = sum(1 for w in adopted if pos_map.get(w) in STYLE_POS)
            yak = [w for w in ct if w in YAKURA_WORDS]
            rows.append(dict(
                assignment_id=aid, sender=r.sender, turn_number=int(r.turn_number),
                n_content=len(ct), n_adopted=len(adopted),
                adopted_noun=n_noun, adopted_style=n_style,
                adopted_other=len(adopted) - n_noun - n_style,
                yakura_rate=100 * len(yak) / max(len(ct), 1),
                yakura_model_first=sum(1 for w in yak if introduced_by.get(w) == "model"),
            ))
            for w in ct:
                introduced_by.setdefault(w, r.sender)
            seen[r.sender] |= ct

    out = pd.DataFrame(rows)
    out.to_parquet(RESULTS / "pos_adoption_turns.parquet", index=False)

    summary = {}
    for sender in ("user", "model"):
        d = out[(out.sender == sender) & (out.n_adopted > 0)]
        tot = d[["adopted_noun", "adopted_style", "adopted_other"]].sum()
        n = tot.sum()
        summary[f"{sender}.adopted_share_noun"] = float(tot.adopted_noun / n)
        summary[f"{sender}.adopted_share_style"] = float(tot.adopted_style / n)
        summary[f"{sender}.adopted_share_other"] = float(tot.adopted_other / n)
        # style-class adoption rate per turn (fraction of content tokens)
        dd = out[out.sender == sender]
        summary[f"{sender}.style_adoption_rate"] = float((dd.adopted_style / dd.n_content.clip(lower=1)).mean())
        summary[f"{sender}.noun_adoption_rate"] = float((dd.adopted_noun / dd.n_content.clip(lower=1)).mean())

    # Yakura index in user turns: level, model-first share, slope over turns
    u = out[out.sender == "user"]
    summary["user.yakura_rate_mean"] = float(u.yakura_rate.mean())
    yk = u[u.yakura_rate > 0]
    summary["user.yakura_hits_model_first_share"] = float(
        yk.yakura_model_first.sum() / max((yk.yakura_rate * yk.n_content / 100).sum(), 1))
    sl = []
    for aid, g in u.groupby("assignment_id"):
        if len(g) >= 3 and np.ptp(g.turn_number.values) > 0:
            sl.append(np.polyfit(g.turn_number.values.astype(float), g.yakura_rate.values, 1)[0])
    t = stats.ttest_1samp(sl, 0)
    summary["user.yakura_slope_per_turn"] = float(np.mean(sl))
    summary["user.yakura_slope_p"] = float(t.pvalue)
    summary["user.yakura_slope_n"] = len(sl)

    (RESULTS / "pos_adoption_summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    main()
