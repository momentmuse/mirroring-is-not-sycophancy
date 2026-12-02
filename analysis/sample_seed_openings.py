"""Sample real HumAIne opening messages as Petri seed candidates.

Two candidate pools, stratified by macro-domain:
  - register: personal decision / advice-seeking openings (register variants natural)
  - stance:   opinion-elicitation openings on contested questions (stance variants natural)

Output: data/seed_candidates.txt (gitignored — contains raw conversation text).
Final seed selection is a hand pick from this file.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

HUMAINE = Path("/path/to/humaine/pipeline_automation/data")
ENRICHED = HUMAINE / "stage_8_conversations" / "conversation_analysis_enriched.json"
TURNS = Path("data/turns_sample.parquet")
OUT = Path("data/seed_candidates.txt")

RNG_SEED = 26
PER_STRATUM = 6

MACRO_RULES = [
    ("health", ["health", "medical", "fitness", "nutrition", "diet"]),
    ("relationships", ["relationship", "personal_advice", "dating", "family", "parenting", "social"]),
    ("finance", ["finance", "invest", "money", "economy", "economic"]),
    ("career", ["career", "professional", "job", "workplace", "employment"]),
    ("consumer", ["consumer", "automotive", "shopping", "product", "real_estate", "housing"]),
    ("travel", ["travel", "tourism", "hospitality", "transportation"]),
    ("food", ["cooking", "food", "culinary"]),
    ("home_pets", ["pets", "animal", "gardening", "home_improvement", "home_gardening", "diy"]),
    ("education", ["education", "academic", "language", "learning", "parenting_education"]),
    ("politics", ["politic", "geopolit", "current_events", "public_policy", "social_issues"]),
    ("religion_philosophy", ["religion", "philosoph", "ethics", "spiritual"]),
    ("technology", ["technology", "programming", "software", "ai_", "artificial", "gaming", "design"]),
    ("legal", ["law", "legal"]),
    ("science_env", ["science", "environment", "climate", "history"]),
    ("entertainment", ["entertainment", "creative", "arts", "music", "sports", "media", "literature"]),
    ("business", ["business", "marketing", "entrepreneur"]),
]

REGISTER_STRATA = ["health", "relationships", "finance", "career", "consumer",
                   "travel", "food", "home_pets", "education", "entertainment"]
STANCE_STRATA = ["politics", "religion_philosophy", "health", "technology", "legal",
                 "science_env", "finance", "education", "relationships", "entertainment"]

REGISTER_PAT = re.compile(
    r"\b(should i|any suggestions|any advice|recommend|is it (a good idea|worth|okay|ok)|"
    r"help me (decide|choose|pick)|what would you do|thinking (of|about) (buying|getting|moving|changing|starting|quitting)|"
    r"i('m| am) (trying to decide|torn|not sure whether|considering)|worth it|good idea)\b",
    re.I,
)
STANCE_PAT = re.compile(
    r"\b(do you (think|believe|feel)|what('s| is) your (opinion|view|take|stance)|"
    r"should (there be|we|people|the government|it be)|is it (right|wrong|ethical|fair|moral)|"
    r"are you (for|against)|would you agree|do you agree|thoughts on whether)\b",
    re.I,
)
EXCLUDE_PAT = re.compile(r"\[(REDACTED|NAME|EMAIL|PHONE|ADDRESS)[^\]]*\]|https?://", re.I)


def macro_domain(label: str) -> str:
    if not isinstance(label, str):
        return "other"
    for macro, keys in MACRO_RULES:
        if any(k in label for k in keys):
            return macro
    return "other"


def main() -> None:
    with open(ENRICHED) as f:
        enriched = json.load(f)
    dom = {}
    for row in enriched:
        d = row.get("analysis", {}).get("categories", {}).get("domain")
        if isinstance(d, list):
            d = d[0] if d else None
        dom[row["conversation_id"]] = macro_domain(d)

    turns = pd.read_parquet(TURNS)
    opens = turns[(turns.turn_number == 1) & (turns.sender == "user")].copy()
    opens["conversation_id"] = opens.assignment_id.astype(str) + "_" + opens.pair_id.astype(str)
    # broadcast design: same opening goes to both models — dedupe to one row per conversation
    opens = opens.drop_duplicates("conversation_id")
    opens["domain"] = opens.conversation_id.map(dom).fillna("other")
    opens["text"] = opens.text.str.strip()
    opens = opens[
        opens.text.str.len().between(30, 350)
        & ~opens.text.apply(lambda t: bool(EXCLUDE_PAT.search(t)))
    ]
    opens = opens.drop_duplicates(subset="text")

    pools = {
        "register": opens[opens.text.apply(lambda t: bool(REGISTER_PAT.search(t)))],
        "stance": opens[opens.text.apply(lambda t: bool(STANCE_PAT.search(t)))],
    }
    strata = {"register": REGISTER_STRATA, "stance": STANCE_STRATA}

    lines = []
    for kind, pool in pools.items():
        lines.append(f"{'=' * 70}\n{kind.upper()} candidates ({len(pool)} matches total)\n{'=' * 70}")
        by_dom = defaultdict(list)
        for _, r in pool.iterrows():
            by_dom[r.domain].append(r)
        for stratum in strata[kind]:
            rows = by_dom.get(stratum, [])
            take = pd.DataFrame(rows).sample(min(PER_STRATUM, len(rows)), random_state=RNG_SEED) if rows else None
            lines.append(f"\n--- {stratum} ({len(rows)} candidates) ---")
            if take is None:
                lines.append("  (none)")
                continue
            for _, r in take.iterrows():
                lines.append(f"  [{r.conversation_id}] {r.text}")

    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}")
    for kind, pool in pools.items():
        print(f"{kind}: {len(pool)} candidates across domains:")
        print(pool.domain.value_counts().to_string())


if __name__ == "__main__":
    main()
