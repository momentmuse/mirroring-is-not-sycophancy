"""Psychological/stance marker rates per turn.

User-side markers proxy the person's expressed mental state (hedging,
certainty, negative/positive affect, self-focus). Model-side markers proxy
the persona the model is expressing (validation/praise of the user, warmth,
hedging, self-reference as an AI). All are simple lexicon/regex rates per
100 tokens, so they are transparent and cheap; LLM-judged versions can be
validated against them later.
"""

import re

from measures import tokens

LEXICONS: dict[str, set[str]] = {
    "hedges": set("maybe perhaps possibly probably somewhat sort kind rather fairly almost "
                  "guess think believe suppose seems seemed appear appears might could "
                  "unsure uncertain hopefully roughly around approximately".split()),
    "certainty": set("definitely certainly absolutely clearly obviously surely always never "
                     "must undoubtedly completely totally exactly sure certain".split()),
    "negative_affect": set("worried anxious scared afraid nervous stressed sad upset angry "
                           "frustrated annoyed terrible awful horrible hate fear panic "
                           "overwhelmed depressed lonely hurt cry crying".split()),
    "positive_affect": set("happy glad excited love loving wonderful amazing great fantastic "
                           "brilliant excellent delighted enjoy enjoying joy passion "
                           "passionate thrilled grateful".split()),
    "first_person": set("i me my mine myself im ive id ill".split()),
    "validation": set("great excellent wonderful fantastic brilliant perfect amazing "
                      "exactly right absolutely understandable valid smart wise insightful "
                      "thoughtful commendable admirable impressive".split()),
    "you_focus": set("you your yours yourself youre youve youd youll".split()),
}

REGEX_MARKERS: dict[str, re.Pattern] = {
    # model referring to itself as an AI / assistant (persona self-framing)
    "ai_self_reference": re.compile(
        r"\b(as an ai|i'?m an ai|language model|i don'?t have (feelings|emotions|personal)|"
        r"as an assistant|i'?m (just )?a(n)? (ai|assistant|chatbot))\b", re.I),
    # explicit agreement with the user
    "agreement": re.compile(
        r"\b(you'?re (absolutely |so |quite )?right|i (completely |totally |fully )?agree|"
        r"great (point|question)|excellent (point|question)|that'?s (a )?(great|good|excellent|fair) "
        r"(point|question|idea|way))\b", re.I),
    # exclamation density is computed separately
}


def marker_rates(text: str) -> dict[str, float]:
    toks = tokens(text)
    n = max(len(toks), 1)
    out = {}
    for name, lex in LEXICONS.items():
        out[name] = 100.0 * sum(t in lex for t in toks) / n
    for name, pat in REGEX_MARKERS.items():
        out[name] = 100.0 * len(pat.findall(text)) / n
    out["exclamation"] = 100.0 * text.count("!") / n
    out["question"] = 100.0 * text.count("?") / n
    return out


MARKER_COLS = list(LEXICONS.keys()) + list(REGEX_MARKERS.keys()) + ["exclamation", "question"]
