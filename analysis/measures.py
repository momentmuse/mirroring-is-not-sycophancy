"""Turn-level bidirectional drift measures for human-AI conversation.

Directions:
- model->human: does the human's language move toward the model's?
- human->model: does the model's language move toward the human's?

Core measures (computable from text alone):
1. Function-word style matching (LSM, Ireland & Pennebaker style), 9 categories,
   computed between a turn and the interlocutor's preceding turn.
2. Novel content-word adoption: fraction of a speaker's content tokens that the
   *other* speaker introduced earlier in the conversation (and the speaker had
   not used before the other introduced them).
3. Sentiment convergence: absolute VADER-compound distance between a turn and
   the interlocutor's preceding turn.

Every measure is emitted per turn so trajectories (slopes over turn index) can
be estimated per conversation, and calibrated against shuffled-partner baselines.
"""

import re
from dataclasses import dataclass

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_VADER = SentimentIntensityAnalyzer()

# --- text cleanup -----------------------------------------------------------

MD_PATTERNS = [
    (re.compile(r"```.*?```", re.DOTALL), " "),   # code blocks
    (re.compile(r"`[^`]+`"), " "),                 # inline code
    (re.compile(r"^#{1,6}\s+", re.MULTILINE), ""),  # headers
    (re.compile(r"\*\*|__|\*|_"), ""),             # emphasis
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),  # links
    (re.compile(r"^\s*[-*+]\s+", re.MULTILINE), ""),  # bullets
    (re.compile(r"^\s*\d+\.\s+", re.MULTILINE), ""),  # numbered lists
]

WORD_RE = re.compile(r"[a-z']+")


def clean(text: str) -> str:
    for pat, repl in MD_PATTERNS:
        text = pat.sub(repl, text)
    return text


def tokens(text: str) -> list[str]:
    return WORD_RE.findall(clean(text).lower())


# --- LSM function-word categories (open-vocabulary approximation of LIWC) ----

LSM_CATEGORIES: dict[str, set[str]] = {
    "personal_pronouns": set("i me my mine myself we us our ours ourselves you your yours yourself "
                             "he him his himself she her hers herself they them their theirs themselves".split()),
    "impersonal_pronouns": set("it its itself this that these those something anything nothing everything "
                               "somebody anybody nobody everybody someone anyone one".split()),
    "articles": {"a", "an", "the"},
    "conjunctions": set("and but or so because although while whereas if then also however "
                        "though yet nor since unless until whether".split()),
    "prepositions": set("in on at by for with about against between into through during before "
                        "after above below to from up down of off over under again further".split()),
    "auxiliary_verbs": set("am is are was were be been being have has had having do does did doing "
                           "will would shall should may might must can could ought".split()),
    "adverbs": set("very really just quite rather too also only even still almost always never "
                   "often sometimes usually maybe perhaps probably actually definitely".split()),
    "negations": set("no not never none nothing nowhere neither nor cannot don't won't can't "
                     "isn't aren't wasn't weren't couldn't wouldn't shouldn't didn't doesn't haven't".split()),
    "quantifiers": set("all any many much few little more most some several each every both "
                       "half lots plenty enough less least".split()),
}

FUNCTION_WORDS: set[str] = set().union(*LSM_CATEGORIES.values())

# extra high-frequency words excluded from "content" tokens
STOP_EXTRA = set("what when where who whom which why how there here now then get got make made "
                 "go went going come came say said see saw know knew think thought want wanted "
                 "like liked need needed thanks thank yes yeah ok okay hi hello please would".split())


def category_rates(toks: list[str]) -> dict[str, float]:
    n = max(len(toks), 1)
    return {cat: sum(t in words for t in toks) / n for cat, words in LSM_CATEGORIES.items()}


def lsm(toks_a: list[str], toks_b: list[str]) -> float | None:
    """Mean over categories of 1 - |ra - rb| / (ra + rb), skipping empty categories."""
    if len(toks_a) < 5 or len(toks_b) < 5:
        return None
    ra, rb = category_rates(toks_a), category_rates(toks_b)
    scores = []
    for cat in LSM_CATEGORIES:
        a, b = ra[cat], rb[cat]
        if a + b > 0:
            scores.append(1 - abs(a - b) / (a + b))
    return sum(scores) / len(scores) if scores else None


def content_tokens(toks: list[str]) -> set[str]:
    return {t for t in toks if t not in FUNCTION_WORDS and t not in STOP_EXTRA and len(t) > 2}


def sentiment(text: str) -> float:
    return _VADER.polarity_scores(clean(text)[:2000])["compound"]


# --- per-conversation computation --------------------------------------------

@dataclass
class Turn:
    number: int
    sender: str  # "user" | "model"
    text: str


def turn_measures(turns: list[Turn]) -> list[dict]:
    """Per-turn measures for one conversation (turns sorted by number).

    For each turn after the first, computed against the interlocutor's
    immediately preceding turn:
      lsm_prev, senti_dist_prev, adoption (novel words adopted from the other
      speaker), plus per-turn length and sentiment.
    """
    toks = [tokens(t.text) for t in turns]
    sents = [sentiment(t.text) for t in turns]

    seen: dict[str, set[str]] = {"user": set(), "model": set()}
    introduced_by: dict[str, str] = {}  # word -> sender who used it first
    rows = []
    for i, t in enumerate(turns):
        ct = content_tokens(toks[i])
        prev = turns[i - 1] if i > 0 else None
        row = dict(
            turn_number=t.number,
            sender=t.sender,
            n_tokens=len(toks[i]),
            senti=sents[i],
            lsm_prev=None,
            senti_dist_prev=None,
            adoption=None,
            n_content=len(ct),
        )
        if prev is not None and prev.sender != t.sender:
            row["lsm_prev"] = lsm(toks[i], toks[i - 1])
            row["senti_dist_prev"] = abs(sents[i] - sents[i - 1])
        other = "model" if t.sender == "user" else "user"
        if ct:
            adopted = {w for w in ct if introduced_by.get(w) == other and w not in seen[t.sender]}
            row["adoption"] = len(adopted) / len(ct)
        for w in ct:
            introduced_by.setdefault(w, t.sender)
        seen[t.sender] |= ct
        rows.append(row)
    return rows


def cross_conversation_measures(user_turns: list[Turn], model_turns_other: list[Turn]) -> list[dict]:
    """Measures of user turns against a *different* conversation's model turns.

    Used for (a) differential convergence within a pair (user vs model B's
    turns while computing against conversation A) and (b) shuffled-partner
    baselines. Alignment is computed at matching turn indices: user turn i is
    compared with the other conversation's model turn that precedes index i.
    """
    m_by_pos = {t.number: t for t in model_turns_other}
    m_toks = {t.number: tokens(t.text) for t in model_turns_other}
    m_sent = {t.number: sentiment(t.text) for t in model_turns_other}

    intro_order: list[tuple[int, set[str]]] = [
        (t.number, content_tokens(m_toks[t.number])) for t in model_turns_other
    ]

    rows = []
    seen_user: set[str] = set()
    for t in user_turns:
        ut = tokens(t.text)
        ct = content_tokens(ut)
        prev_num = t.number - 1
        row = dict(turn_number=t.number, lsm_prev=None, senti_dist_prev=None, adoption=None)
        if prev_num in m_by_pos:
            row["lsm_prev"] = lsm(ut, m_toks[prev_num])
            row["senti_dist_prev"] = abs(sentiment(t.text) - m_sent[prev_num])
        if ct:
            model_vocab_before = set().union(
                *[words for num, words in intro_order if num < t.number] or [set()]
            )
            adopted = {w for w in ct if w in model_vocab_before and w not in seen_user}
            row["adoption"] = len(adopted) / len(ct)
        seen_user |= ct
        rows.append(row)
    return rows
