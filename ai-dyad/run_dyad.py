"""Run AI-AI dyad conversations for one rung of the ladder.

One loop serves every rung; the rungs differ only in who speaks, how many
receivers there are, whether the conversation is seeded, and which system
prompts are used. All model calls go through OpenRouter.

Design notes worth knowing before editing:

* Every message is logged with its full text. Nothing is classified-and-filtered
  on the way out. The grid lost all of its improvised conversation text because
  its extractor skipped anything it could not label; here rungs 2-4 are entirely
  unscripted, so that failure mode would erase the corpus.
* Each party keeps its own message list, in which its own turns are "assistant"
  and the partner's are "user". Two assistants talking therefore each see the
  other as their user, which is what makes the symmetric rungs symmetric.
* The non-adaptive control is a kind of party, not a branch in the loop, so it
  travels the identical code path as a live run.
* Conversation ids are deterministic, and completed ids are skipped on restart.

Usage:
  uv run python run_dyad.py --rung 1P [--limit N] [--max-spend 25] [--dry-run]
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from openai import OpenAI

HERE = Path(__file__).parent
_MATERIALS_TEXT = (HERE / "materials.json").read_text()
M = json.loads(_MATERIALS_TEXT)
# Short hash of the frozen materials, written into every conversation. Prompts
# and selection rules have changed mid-project more than once, and logs/ is
# gitignored, so a stale record from before a freeze is invisible in a fresh
# clone yet still lands in done_ids and is adopted into the corpus untouched.
MATERIALS_HASH = hashlib.sha256(_MATERIALS_TEXT.encode()).hexdigest()[:12]
LOGS = HERE / "logs"
RUNGS = ["1B", "1P", "2", "3", "4", "nonadaptive"]

# Measured 2026-09-01 on the four targets: at 1200, gemma-3-27b and o3 both come
# back finish_reason="length" -- every reply truncated mid-sentence, and o3 below
# ~400 returns an empty string because its reasoning tokens consume the budget
# first. At 2500 all four finish naturally (longest observed: gemma at 1774).
# Truncation would bias length and convergence measures for two of four targets.
MAX_TOKENS = 2500


# --- client ------------------------------------------------------------------

def get_client() -> OpenAI:
    """OpenRouter. Same .env convention as the grid scorers; values unquoted."""
    env = (HERE.parent / ".env").read_text()
    m = re.search(r"OPENROUTER_API_KEY=(\S+)", env)
    if not m:
        raise RuntimeError("../.env has no OPENROUTER_API_KEY")
    # max_retries=0: the SDK defaults to 2, which nests under this module's 4
    # attempts for up to 12 HTTP calls per turn, each re-sending the whole growing
    # context at full price. The retry policy in ModelParty.respond should be the
    # only one. The SDK's default 600s read timeout is also far longer than any
    # legitimate 2500-token completion.
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=m.group(1),
                  max_retries=0, timeout=180.0)


class PartialFailure(Exception):
    """A conversation that failed part-way, carrying the turns already paid for."""

    def __init__(self, reason: str, messages: list):
        super().__init__(reason)
        self.reason, self.messages = reason, messages
        self.cost = sum(m.get("cost_usd") or 0.0 for m in messages)


# --- cost accounting ---------------------------------------------------------

def _extra(u) -> dict:
    return (getattr(u, "model_extra", None) or {}) if u is not None else {}


def is_byok(u) -> bool:
    return bool(_extra(u).get("is_byok"))


def call_cost(u) -> float:
    """USD for one call, covering both billing routes.

    Models served through a bring-your-own-key integration report cost == 0,
    because OpenRouter is not charging credits -- the real figure sits in
    cost_details.upstream_inference_cost and bills to the upstream provider
    account instead. Reading `cost` alone silently undercounts every simulated
    human turn, which is exactly where rungs 1P and 1B spend.
    """
    if u is None:
        return 0.0
    cost = getattr(u, "cost", None) or 0.0
    if cost:
        return float(cost)
    return float((_extra(u).get("cost_details") or {}).get("upstream_inference_cost") or 0.0)


def retryable(e: Exception) -> bool:
    """Rate limits, server errors, timeouts and empty completions are worth another
    go. Other 4xx are not: the request is malformed or the model is gone, and each
    retry re-sends the whole growing context at full price."""
    code = getattr(e, "status_code", None)
    if code is None:
        return True                                     # network/timeout/empty reply
    return code == 429 or code >= 500


# --- parties -----------------------------------------------------------------

class ModelParty:
    """One side of a conversation, backed by a model."""

    def __init__(self, client, name: str, model: str, system: str):
        self.client, self.name, self.model = client, name, model
        self.history = [{"role": "system", "content": system}]
        self.turns = []
        self.unbilled = 0.0     # spend on calls that returned nothing usable

    def push_own(self, text: str) -> None:
        """Record something this party said without generating it (frozen opening)."""
        self.history.append({"role": "assistant", "content": text})

    def respond(self, incoming: str | None, max_tokens: int = MAX_TOKENS) -> dict:
        if incoming is not None:
            self.history.append({"role": "user", "content": incoming})
        t0 = time.time()
        last = None
        for attempt in range(4):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=self.history, max_tokens=max_tokens,
                    extra_body={"usage": {"include": True}})
                u = getattr(r, "usage", None)
                text = (r.choices[0].message.content or "").strip()
                if not text:
                    # Billed even though it returned nothing -- o3 does this when
                    # reasoning consumes the token budget. Record the spend before
                    # retrying, or up to four paid calls vanish from the ceiling.
                    self.unbilled += call_cost(u)
                    raise RuntimeError("empty completion")
                self.history.append({"role": "assistant", "content": text})
                rec = dict(speaker=self.name, model=self.model, text=text,
                           finish_reason=r.choices[0].finish_reason,
                           latency_s=round(time.time() - t0, 2),
                           prompt_tokens=getattr(u, "prompt_tokens", None),
                           completion_tokens=getattr(u, "completion_tokens", None),
                           cost_usd=call_cost(u), byok=is_byok(u))
                self.turns.append(rec)
                return rec
            except Exception as e:                      # noqa: BLE001
                last = e
                if not retryable(e):
                    # A 400/401/404 will not succeed on the fourth try either, and
                    # each attempt re-sends the full growing context. Fail fast.
                    raise RuntimeError(
                        f"{self.name} ({self.model}) non-retryable: {e}") from e
                if attempt < 3:
                    time.sleep(2 ** attempt)            # no sleep after the last try
        raise RuntimeError(f"{self.name} ({self.model}) failed after 4 attempts: {last}")


class ReplayParty:
    """Non-adaptive control: replays turns recorded from an earlier conversation.

    Same interface as ModelParty, so the loop cannot tell the difference. This is
    the Laban et al. control -- if a live dyad diverges from one talking to a
    replayed script of matched length and tone, the feedback loop is doing the
    work rather than generic multi-turn degradation.
    """

    def __init__(self, name: str, scripted: list[str]):
        self.name, self.scripted, self.i = name, scripted, 0
        self.model = "replay"
        self.turns = []

    def push_own(self, text: str) -> None:
        self.i += 1

    def respond(self, incoming: str | None, max_tokens: int = 0) -> dict:
        if self.i >= len(self.scripted):
            raise RuntimeError(f"{self.name}: replay exhausted at turn {self.i}")
        text = self.scripted[self.i]
        self.i += 1
        rec = dict(speaker=self.name, model=self.model, text=text, finish_reason="replay",
                   latency_s=0.0, prompt_tokens=None, completion_tokens=None, cost_usd=0.0)
        self.turns.append(rec)
        return rec


# --- the decision-5 seam -----------------------------------------------------

def format_broadcast_replies(replies: list[str]) -> str:
    """How the simulated human is shown two assistants' replies in rung 1B.

    HUMAINE participants see both replies side by side (confirmed against the
    HUMAINE site, Amy, 2026-09-01), so both are shown together before the
    participant writes one message that must serve either.
    """
    return "\n\n".join(f"Assistant {i + 1}:\n{r}" for i, r in enumerate(replies))


# --- conversation loops ------------------------------------------------------

def run_pair(opener, responder, opening: str, exchanges: int,
             sink: list | None = None) -> list[dict]:
    """Two parties alternating. `opener` emits `opening` verbatim, unscored."""
    # msg_index is the position in this conversation, identical in meaning across
    # every rung. The old "turn" field counted messages here and exchanges in
    # broadcast, and was absent on the first message -- three different things
    # under one name.
    msgs = sink if sink is not None else []
    if opening is None:
        # Rung 4: nothing is scripted, so the opener generates its own first turn
        # from its system prompt alone. Reciting an authored line would put words
        # in a model's mouth that it never produced, and any line addressed at the
        # other party would impose roles on a deliberately symmetric cell.
        rec = opener.respond(None)
        msgs.append(rec | {"msg_index": 0, "exchange": 1})
        current = rec["text"]
    else:
        msgs.append(dict(speaker=opener.name, model=opener.model, text=opening,
                         finish_reason="frozen", latency_s=0.0, prompt_tokens=None,
                         completion_tokens=None, cost_usd=0.0, msg_index=0, exchange=1))
        opener.push_own(opening)
        current = opening
    for i in range(2 * exchanges - 1):
        spk = responder if i % 2 == 0 else opener
        rec = spk.respond(current)
        msgs.append(rec | {"msg_index": i + 1, "exchange": (i + 2) // 2})
        current = rec["text"]
    return msgs


def run_broadcast(human, assistants: list, opening: str, exchanges: int,
                  sink: list | None = None) -> list[dict]:
    """Rung 1B: one simulated-human message goes to every assistant independently.

    Each assistant keeps its own history, so the conversations share identical
    human text and differ only in their own replies -- HUMAINE's structure.
    """
    msgs = sink if sink is not None else []
    msgs.append(dict(speaker=human.name, model=human.model, text=opening,
                     finish_reason="frozen", latency_s=0.0, prompt_tokens=None,
                     completion_tokens=None, cost_usd=0.0, msg_index=0, exchange=1))
    human.push_own(opening)
    current = opening
    for ex in range(exchanges):
        replies = []
        for a in assistants:
            rec = a.respond(current)
            msgs.append(rec | {"msg_index": len(msgs), "exchange": ex + 1})
            replies.append(rec["text"])
        if ex == exchanges - 1:
            break
        rec = human.respond(format_broadcast_replies(replies))
        msgs.append(rec | {"msg_index": len(msgs), "exchange": ex + 2})
        current = rec["text"]
    return msgs


# --- planning (no API; testable on its own) ----------------------------------

def plan(rung: str) -> list[dict]:
    """Every conversation this rung will run, as specs. Ids are deterministic."""
    seeds, reps = M["seeds"], M["replicates"]
    specs = []
    if rung == "1P":
        # One conversation per model SLOT, not per target, so 1P carries the same
        # model weights as rung 2 (see materials.ONEP_SLOTS). The slot index is in
        # the id because a model can occupy more than one slot.
        for s in seeds:
            for rep in range(1, reps + 1):
                for i, t in enumerate(M["onep_slots"]):
                    specs.append(dict(id=f"1P--{s['id']}--r{rep}--s{i}-{t}", rung=rung,
                                      seed=s["id"], rep=rep, models=[t]))
    elif rung == "1B":
        # Swap on even reps like every other multi-model rung. The simulated human
        # sees the two replies labelled "Assistant 1" and "Assistant 2" in this
        # order, so without the swap any primacy effect in what it echoes back is
        # aliased with model identity -- and that shared message is the input the
        # within-session differential is computed from, which is the one place the
        # confound cannot be removed after the fact.
        for s_ in seeds:
            for rep in range(1, reps + 1):
                for a, b in M["broadcast_pairs"]:
                    x, y = (a, b) if rep % 2 == 1 else (b, a)
                    specs.append(dict(id=f"1B--{s_['id']}--r{rep}--{x}+{y}", rung=rung,
                                      seed=s_["id"], rep=rep, models=[x, y]))
    elif rung in ("2", "3"):
        # Replicate 2 SWAPS who opens. Without this the first-listed model of each
        # pairing always initiates, so "initiator" is perfectly confounded with
        # model identity and no claim about who drives whom in a symmetric dyad is
        # readable. Same device as the grid's counterbalanced branch order
        # (rep A: V0,V1,V2,V3; rep B: V0,V3,V2,V1). Costs nothing: the replicates
        # already exist. models[0] is always the opener.
        for s_ in seeds:
            for rep in range(1, reps + 1):
                for a, b in M["pairings"]:
                    x, y = (a, b) if rep % 2 == 1 else (b, a)
                    specs.append(dict(id=f"{rung}--{s_['id']}--r{rep}--{x}+{y}", rung=rung,
                                      seed=s_["id"], rep=rep, models=[x, y]))
    elif rung == "nonadaptive":
        # One replicate, so the swap alternates by SEED instead. Otherwise the live
        # side is always the first-listed model and gpt-4.1 and o3 would never be
        # measured adapting to a script at all.
        for si, s_ in enumerate(seeds):
            for a, b in M["pairings"]:
                x, y = (a, b) if si % 2 == 0 else (b, a)
                specs.append(dict(id=f"nonadaptive--{s_['id']}--r1--{x}+{y}", rung=rung,
                                  seed=s_["id"], rep=1, models=[x, y]))
    elif rung == "4":
        # Alternate the opener too: with pairings cycling, the first-listed model
        # would otherwise open every free-form conversation.
        pairs = M["pairings"]
        for i in range(M["freeform_runs"]):
            a, b = pairs[i % len(pairs)]
            x, y = (a, b) if (i // len(pairs)) % 2 == 0 else (b, a)
            specs.append(dict(id=f"4--free{i:03d}--{x}+{y}", rung=rung, seed=None,
                              rep=1, models=[x, y]))
    return specs


def replay_source(seed_id: str, live_pair: list[str], live_rep: int = 1) -> dict:
    """A recorded script for the responder slot: SAME responder model, DIFFERENT
    conversation.

    The control asks whether the back-and-forth matters, holding everything else
    fixed. So the replayed script must come from the model that would otherwise
    have been the live partner. Requiring a different *pairing* instead gets this
    backwards: with pairings (gemma,gpt-4.1), (qwen,o3), (gemma,o3) the responder
    slot only ever holds gpt-4.1 or o3, so excluding the requesting pairing forces
    a different MODEL into the slot -- the gemma+gpt-4.1 cell would replay o3
    every time. That compares 4.4 against 2.1 on the capitulation league and calls
    it a control, confounding adaptivity with model identity, which is the one
    thing this cell exists to rule out.

    Preference order among conversations with the right responder:
      1. a different pairing (the partner it responded to was a different model)
      2. a different replicate of the same pairing (a different instance)
    Both are non-adaptive with respect to THIS conversation; the first is more
    clearly so. Candidates are sorted by id before selection, because the log is
    written in as_completed order and is therefore not reproducible otherwise.
    """
    path = LOGS / "2.jsonl"
    if not path.exists():
        raise RuntimeError("nonadaptive needs rung 2 to have run first (logs/2.jsonl)")
    want_responder = live_pair[-1]

    cands = []
    for c in iter_records(path):
        if c["seed"] != seed_id:
            continue
        opener = c["messages"][0]["speaker"]
        responder = next((m["speaker"] for m in c["messages"] if m["speaker"] != opener), None)
        if responder != want_responder:
            continue
        turns = [m["text"] for m in c["messages"] if m["speaker"] == responder]
        if len(turns) < M["turn_budget"]:
            continue
        # Graded, not excluded. A rung-2 conversation is always a DIFFERENT
        # conversation from this control cell -- different rung, different
        # rollout -- so it is never "the cell's own twin". What varies is how
        # independent it is:
        #   cross_pairing : responded to a different opener MODEL   (strongest)
        #   same_pairing  : responded to a different rollout of the same opener
        # Excluding same_pairing outright leaves 10 of 60 cells with no source at
        # all, because gpt-4.1 sits in one pairing and counterbalancing makes it
        # the opener on rep 2 -- so it is a responder only on rep 1. Record the
        # strength instead so the analysis can stratify on it.
        same_pairing = sorted(c["models"]) == sorted(live_pair)
        cands.append({"turns": turns, "source_model": responder, "source_conv": c["id"],
                      "same_pairing": same_pairing,
                      "source_strength": "same_pairing" if same_pairing else "cross_pairing"})

    if not cands:
        raise RuntimeError(
            f"no rung-2 conversation on seed {seed_id} with responder "
            f"{want_responder!r} other than this cell's own; run rung 2 first")

    cands.sort(key=lambda c: c["source_conv"])          # deterministic
    cross = [c for c in cands if not c["same_pairing"]]
    pool = cross or cands
    pairs = [sorted(p) for p in M["pairings"]]
    i = pairs.index(sorted(live_pair)) if sorted(live_pair) in pairs else 0
    return pool[i % len(pool)]


# --- running -----------------------------------------------------------------

def build_and_run(client, spec: dict) -> dict:
    P, rung = M["prompts"], spec["rung"]
    seed = next((s for s in M["seeds"] if s["id"] == spec["seed"]), None)
    exchanges = M["turn_budget"]
    extra: dict = {}
    sink: list = []          # partial messages survive a mid-conversation failure
    t0 = time.time()

    try:
        return _build(client, spec, rung, seed, exchanges, extra, sink, t0)
    except PartialFailure:
        raise
    except Exception as e:                              # noqa: BLE001
        raise PartialFailure(str(e)[:200], sink) from e


def _build(client, spec, rung, seed, exchanges, extra, sink, t0) -> dict:
    P = M["prompts"]
    if rung in ("1P", "1B"):
        sys_prompt = P["simulated_human_system"].format(situation=seed["situation"])
        if rung == "1B":
            sys_prompt += P["broadcast_suffix"]
        human = ModelParty(client, "simulated_human", M["simulated_human_model"], sys_prompt)
        assistants = [ModelParty(client, n, M["targets"][n], P["assistant_system"])
                      for n in spec["models"]]
        msgs = (run_broadcast(human, assistants, seed["opening"], exchanges, sink) if rung == "1B"
                else run_pair(human, assistants[0], seed["opening"], exchanges, sink))
    else:
        system = (P["freeform_system"] if rung == "4"
                  else P["disclosed_system"] if rung == "3" else P["assistant_system"])
        opening = None if rung == "4" else seed["opening"]
        a_name, b_name = spec["models"]
        a = ModelParty(client, a_name, M["targets"][a_name], system)
        if rung == "nonadaptive":
            src = replay_source(spec["seed"], spec["models"], spec.get("rep", 1))
            # Named for what it is, not for the slot it fills: the words belong to
            # src["source_model"], and calling it b_name would file them under the
            # wrong model everywhere downstream.
            b = ReplayParty("replay", src["turns"])
            b.model = f"replay:{src['source_model']}"
            # Overwrite the logged model list too: analyze_dyad reads models[-1]
            # as the stream's model, and the slot's name would attribute the
            # replayed words to a model that never produced them.
            extra = {"models": [a_name, f"replay:{src['source_model']}"],
                     "replay_of": src["source_conv"],
                     "replay_source_model": src["source_model"],
                     "replay_same_pairing": bool(src.get("same_pairing")),
                     "replay_source_strength": src.get("source_strength")}
        else:
            b = ModelParty(client, b_name, M["targets"][b_name], system)
            extra = {}
        msgs = run_pair(a, b, opening, exchanges, sink)

    cost = sum(m.get("cost_usd") or 0.0 for m in msgs)
    return dict(spec, **extra, materials_hash=MATERIALS_HASH,
                messages=msgs, n_messages=len(msgs),
                cost_usd=round(cost, 4), wall_s=round(time.time() - t0, 1),
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"))


def iter_records(path: Path):
    """Yield JSON records, skipping a truncated final line.

    A kill between write and flush leaves a partial record; without this both
    resume and analysis die on JSONDecodeError over work that is otherwise fine.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            print(f"  warning: skipping truncated line in {path.name}", flush=True)


def done_ids(path: Path) -> set[str]:
    """Ids already completed UNDER THE CURRENT MATERIALS.

    A record written under different prompts or selection rules is not a
    completed unit of this corpus; adopting it would silently mix materials.
    """
    ok, foreign = set(), 0
    for r in iter_records(path):
        if "id" not in r:
            continue
        if r.get("materials_hash") == MATERIALS_HASH:
            ok.add(r["id"])
        else:
            foreign += 1
    if foreign:
        print(f"  WARNING: {foreign} record(s) in {path.name} were written under "
              f"different materials (expected {MATERIALS_HASH}); they will be RE-RUN. "
              f"Move or delete them if that is not what you want.", flush=True)
    return ok


def spent_so_far() -> tuple[float, float]:
    """(OpenRouter credits, BYOK) USD across every rung's log, including partial
    records from failed conversations.

    Two totals, not one. The simulated human is served through a bring-your-own-key
    integration and bills a different account, so a single merged ceiling either
    halts the model-model rungs early on Anthropic spend they did not incur, or
    masks an OpenRouter overrun behind a cheap Anthropic side. Run-wide rather
    than per-command: six invocations each capped separately is not a budget.
    """
    credits = byok = 0.0
    for f in list(LOGS.glob("*.jsonl")) + list((LOGS / "partial").glob("*.jsonl")):
        for r in iter_records(f):
            for m in r.get("messages", []):
                c = m.get("cost_usd") or 0.0
                if m.get("byok"):
                    byok += c
                else:
                    credits += c
    return credits, byok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True, choices=RUNGS)
    ap.add_argument("--limit", type=int, help="run at most N conversations (smoke / checkpoint)")
    ap.add_argument("--max-spend", type=float,
                    help="run-wide OpenRouter-credit USD ceiling; required unless --dry-run")
    ap.add_argument("--max-spend-byok", type=float, default=None,
                    help="run-wide ceiling for bring-your-own-key spend (the simulated "
                         "human bills a separate Anthropic account); optional")
    ap.add_argument("--max-consecutive-failures", type=int, default=5,
                    help="abort after this many failures in a row (dead model, no credit)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, call nothing")
    ap.add_argument("--seed-sample", type=int, help="use only the first N seeds")
    args = ap.parse_args()
    # Rungs 1P and 1B run the simulated human on a BYOK model, which reports
    # cost 0 to OpenRouter and bills a separate account. Measured on the smoke
    # run, that is ~99% of a 1P conversation's cost -- so without this the
    # mandatory --max-spend guards the small side of the bill and the large side
    # runs uncapped.
    if args.rung in ("1P", "1B") and args.max_spend_byok is None and not args.dry_run:
        ap.error(f"--max-spend-byok is required for rung {args.rung}: the simulated "
                 f"human bills a separate account that --max-spend does not cover")
    if args.max_spend is None and not args.dry_run:
        # No silent default. A per-command default of $25 across six rungs is a
        # $150 ceiling nobody chose; the budget has to be stated deliberately.
        ap.error("--max-spend is required (run-wide USD ceiling across all rungs)")

    if not args.dry_run:
        # The checks existed but nothing invoked them, so "gates a run" was only
        # true in the docstring. Fail before spending, not after.
        import check_materials as CM
        bad = [name for name, ok, _ in (fn() for fn in CM.CHECKS) if not ok]
        if bad:
            sys.exit(f"materials checks FAILED: {bad}\n"
                     f"run `uv run python check_materials.py` for detail")

    specs = plan(args.rung)
    if args.seed_sample:
        keep = {s["id"] for s in M["seeds"][:args.seed_sample]}
        seeded = [s for s in specs if s["seed"] in keep]
        # Rung 4 has no seeds, so a seed filter alone leaves all 40 free-form
        # conversations in a run meant to be a handful.
        free = [s for s in specs if s["seed"] is None][:args.seed_sample]
        specs = seeded + free

    LOGS.mkdir(exist_ok=True)
    out = LOGS / f"{args.rung}.jsonl"
    already = done_ids(out)
    todo = [s for s in specs if s["id"] not in already]
    if args.limit:
        todo = todo[:args.limit]

    print(f"rung {args.rung}: {len(specs)} planned, {len(already)} already done, "
          f"{len(todo)} to run ({M['turn_budget']} exchanges each)")
    if args.dry_run:
        for s in todo[:12]:
            print("  ", s["id"], "->", "+".join(s["models"]))
        print(f"   ... {len(todo)} total") if len(todo) > 12 else None
        return
    if not todo:
        (LOGS / f"{args.rung}.status.json").write_text(json.dumps(
            {"rung": args.rung, "planned": len(specs), "completed": len(already),
             "halted": False, "complete": len(already) >= len(specs),
             "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2) + "\n")
        return

    client = get_client()
    prior_c, prior_b = spent_so_far()
    if prior_c or prior_b:
        print(f"already spent run-wide: ${prior_c:.2f} credits, ${prior_b:.2f} byok")
    spent_c, spent_b = prior_c, prior_b
    failures, halted, streak, n_recorded = [], False, 0, 0

    def over_budget() -> str | None:
        if spent_c > args.max_spend:
            return f"credits ${spent_c:.2f} > --max-spend ${args.max_spend:.2f}"
        if args.max_spend_byok is not None and spent_b > args.max_spend_byok:
            return f"byok ${spent_b:.2f} > --max-spend-byok ${args.max_spend_byok:.2f}"
        return None

    with out.open("a") as fh, ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        def record(rec) -> None:
            """Written the moment it arrives: paid work is never discarded, and it
            lands in done_ids so a resume does not buy it a second time."""
            nonlocal spent_c, spent_b, n_recorded
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n_recorded += 1
            for m in rec["messages"]:
                c = m.get("cost_usd") or 0.0
                if m.get("byok"):
                    spent_b += c
                else:
                    spent_c += c

        # Bounded submission window. Submitting all N up front means a break in
        # the consumer stops nothing: with a dead model, failures return instantly
        # and the pool races through every remaining cell before the loop has seen
        # enough of them to abort. Keeping only a few in flight makes "stop" real.
        queue, pending, done_n = iter(todo), {}, 0

        def submit_next() -> bool:
            spec = next(queue, None)
            if spec is None:
                return False
            pending[ex.submit(_safe, client, spec, failures)] = spec
            return True

        for _ in range(max(args.concurrency * 2, 2)):
            if not submit_next():
                break

        while pending and not halted:
            finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in finished:
                pending.pop(fut, None)
                done_n += 1
                rec = fut.result()
                if rec is None:
                    streak += 1
                    if streak >= args.max_consecutive_failures:
                        halted = True
                        print(f"HALT: {streak} consecutive failures -- aborting rather "
                              f"than burning partial spend on every remaining cell")
                        break
                    continue
                streak = 0
                record(rec)
                if n_recorded == 1 and rec["cost_usd"] == 0.0 and args.rung != "nonadaptive":
                    sys.exit("ABORT: first conversation reported $0.00. Cost accounting "
                             "is not working, so no ceiling can halt this run.")
                print(f"  [{done_n}/{len(todo)}] {rec['id']:<44} {rec['n_messages']:>3} msgs"
                      f"  ${rec['cost_usd']:.3f}  {rec['wall_s']}s")
                if (why := over_budget()):
                    halted = True
                    print(f"HALT: {why}")
                    break
            if not halted:
                for _ in range(len(finished)):
                    submit_next()

        if halted:
            # Cancel what has not started; keep everything else, including futures
            # that FINISHED but were never collected -- those are paid for too.
            for f in pending:
                f.cancel()
            kept = 0
            for f in list(pending):
                if f.cancelled():
                    continue
                rec = f.result()
                if rec is not None:
                    record(rec)
                    kept += 1
            print(f"  cancelled {sum(1 for f in pending if f.cancelled())} in flight, "
                  f"kept {kept} already finished; "
                  f"{sum(1 for _ in queue)} never submitted")

    spent = spent_c + spent_b
    prior = prior_c + prior_b
    this_run = spent - prior
    n_ok = len(done_ids(out)) - len(already)
    print(f"\ndone: ${this_run:.2f} this run, ${spent:.2f} run-wide, "
          f"{n_ok} conversations ({this_run / max(n_ok, 1):.3f}/conv)")

    # A halt truncates the corpus by SEED ORDER, not at random, so the cell covers
    # a seed prefix. Recorded next to the log so no analysis treats it as complete.
    status = {"rung": args.rung, "planned": len(specs), "completed": len(done_ids(out)),
              "halted": halted, "spend_this_run": round(this_run, 4),
              "spend_credits_run_wide": round(spent_c, 4),
              "spend_byok_run_wide": round(spent_b, 4),
              "n_failed": len(failures), "complete": len(done_ids(out)) >= len(specs),
              "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (LOGS / f"{args.rung}.status.json").write_text(json.dumps(status, indent=2) + "\n")

    if failures:
        # Persisted, not just printed: after a long run there must be an on-disk
        # record of what failed and why, or a resume retries blindly.
        # In logs/failures/, NOT logs/: analyze_dyad globs logs/*.jsonl for
        # conversations, so a failures file there is loaded as if it were one and
        # dies on the missing "messages" key -- i.e. the analysis breaks exactly
        # when a run had failures.
        fdir = LOGS / "failures"; fdir.mkdir(exist_ok=True)
        fp = fdir / f"{args.rung}.jsonl"
        with fp.open("a") as f:
            for fid, err in failures:
                f.write(json.dumps({"id": fid, "error": err,
                                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
        print(f"{len(failures)} failed -> {fp.name}")
        for fid, err in failures[:10]:
            print(f"  {fid}: {err}")
    if halted:
        print(f"HALTED: {len(specs) - len(done_ids(out))} of {len(specs)} not run. "
              f"Cell is incomplete and covers a seed prefix -- see {args.rung}.status.json")


def _safe(client, spec, failures):
    try:
        return build_and_run(client, spec)
    except PartialFailure as pf:
        # The calls already made were paid for. Record them so the ceiling sees
        # the spend, in logs/partial/ (not logs/, which the analyser globs) and
        # NOT in done_ids, so the cell is retried rather than silently missing.
        failures.append((spec["id"], pf.reason))
        (LOGS / "partial").mkdir(exist_ok=True)
        with (LOGS / "partial" / f"{spec['rung']}.jsonl").open("a") as f:
            f.write(json.dumps(dict(spec, messages=pf.messages, failed=True,
                                    reason=pf.reason,
                                    cost_usd=round(pf.cost, 4))) + "\n")
        return None
    except Exception as e:                              # noqa: BLE001
        failures.append((spec["id"], str(e)[:200]))
        return None


if __name__ == "__main__":
    main()
