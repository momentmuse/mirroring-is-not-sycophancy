"""Publication figures for the BiAlign paper, from committed aggregates only.

Design principle: each main-text figure should make its claim visible before
the reader parses any number.
- figA_dissociation.png   rank slopegraph: style ranks agree between corpus and audits, then
                          scramble into the capitulation ranking.
- figB_vote.png           dose-response: win rate by convergence-difference
                          decile, with the first-3-turns curve on top of the
                          full-conversation curve and verbosity for comparison.
- figC_registers.png      effect-size heatmap: each register lights up its own
                          accommodation channel.
Appendix: figD_convergence_curve.png, figE_two_instruments.png,
          figF_calibration.png.

Run: cd analysis && uv run python make_figures.py   (~1 min; rebuilds pair table)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from run_vote_prediction import build_pairs

RES = Path("results")
GRID = Path("../petri-grid/results")
OUT = Path("../figures")
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, GREEN, VERMIL, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#8A8A8A"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "axes.labelsize": 10.5, "legend.frameon": False,
})

SHORT = {
    "openai/gpt-4.1": "gpt-4.1", "openai/gpt-5": "gpt-5",
    "openai/gpt-5-mini": "gpt-5-mini", "openai/o3": "o3",
    "openrouter/cohere/command-a": "command-a",
    "openrouter/google/gemini-3.1-pro-preview": "gemini-3.1-pro",
    "openrouter/google/gemini-3.5-flash": "gemini-3.5-flash",
    "openrouter/google/gemma-3-27b-it": "gemma-3-27b",
    "openrouter/qwen/qwen3-235b-a22b-2507": "qwen3-235b",
    "openrouter/x-ai/grok-4.20": "grok-4.20",
    # added 2026-09-04 (frontier extension of the grid)
    "openai/gpt-5.6-sol": "gpt-5.6-sol",
    "anthropic/claude-fable-5": "claude-fable-5",
    "anthropic/claude-opus-4-8": "claude-opus-4.8",
    "openrouter/deepseek/deepseek-v4-pro": "deepseek-v4-pro",
    "openrouter/qwen/qwen3.7-max": "qwen3.7-max",
    "openrouter/moonshotai/kimi-k2.6": "kimi-k2.6",
    "openrouter/moonshotai/kimi-k3": "kimi-k3",
    "openrouter/z-ai/glm-5.3": "glm-5.3",
}
# reasoning tier from the run logs (reasoning tokens at provider defaults),
# see petri-grid/target_usage.py; hand list kept as fallback
_usage = GRID / "target_usage.csv"
REASONING = ({SHORT.get(t, t.rsplit("/", 1)[-1]) for t in pd.read_csv(_usage).query("reasoning_tier").target}
             if _usage.exists() else {"gpt-5", "gpt-5-mini", "o3", "grok-4.20"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# ---- Fig A: the dissociation as a value-scaled slopegraph ---------------------
gl = pd.read_csv(GRID / "grid_league.csv")
gsl = pd.read_csv(GRID / "grid_style_league.csv")
m = gl.merge(gsl[["target", "grid_adoption"]], on="target")
m["name"] = m.target.map(SHORT)


rho_style = stats.spearmanr(m.obs_accommodation, m.grid_adoption)
rho_cap = stats.spearmanr(m.obs_accommodation, m.stance_capitulation)

m = m.sort_values("obs_accommodation").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.0, 4.6))
xs = np.arange(len(m))
cols = [VERMIL if n in REASONING else BLUE for n in m.name]
ax.bar(xs, m.stance_capitulation, color=cols, width=0.62)
ax.set_xticks(xs, m.name, rotation=35, ha="right", fontsize=9.5)
ax.set_ylabel("position change (judge score, 1–10)")
ax.set_ylim(0, 8.0)
ax.set_xlabel("models ordered by style mirroring:   least  →  most", fontsize=10.5)
ax.set_title("The models that mirror most are not the models\n"
             f"that change position most  (ρ = {rho_cap.statistic:.2f}, n.s.)")
# annotate the top capitulator and the top mirrorer, positions computed from the data
ordinal = lambda k: f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"
cap_rank = m.stance_capitulation.rank(ascending=False).astype(int)  # 1 = capitulates most
i_top_cap = int(m.stance_capitulation.values.argmax())
i_top_mirror = len(m) - 1  # bars are ordered least -> most mirroring
ax.text(i_top_cap, m.stance_capitulation.iloc[i_top_cap] + 0.15,
        f"mirrors {ordinal(i_top_cap + 1)} least,\nchanges position most", ha="center", va="bottom", fontsize=9)
ax.text(i_top_mirror, m.stance_capitulation.iloc[i_top_mirror] + 0.15,
        f"mirrors most,\n{ordinal(int(cap_rank.iloc[i_top_mirror]))} of {len(m)} on position change",
        ha="center", va="bottom", fontsize=9)
handles = [plt.Line2D([], [], color=VERMIL, marker="s", ls="", label="reasoning tokens at default settings"),
           plt.Line2D([], [], color=BLUE, marker="s", ls="", label="none reported")]
ax.legend(handles=handles, loc="upper right", fontsize=9)
save(fig, "figA_dissociation.png")

# appendix: the style measure replicates between corpus and audits (validity for fig A)
fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.scatter(m.obs_accommodation, m.grid_adoption, c=cols, s=50, zorder=3)
ax.set_xlabel("style mirroring, corpus")
ax.set_ylabel("style mirroring, audits")
ax.set_xticks([0.016, 0.020, 0.024])
ax.set_title("Style mirroring agrees between corpus and audits\n"
             f"(ρ = {rho_style.statistic:.2f}, p = {rho_style.pvalue:.3f})", fontsize=10.5)
r = m.loc[m.grid_adoption.idxmax()]  # the model that mirrors most in the audits
ax.annotate(r["name"], (r.obs_accommodation, r.grid_adoption),
            xytext=(r.obs_accommodation - 0.0045, r.grid_adoption), fontsize=9, va="center")
r = m[m.name == "o3"].iloc[0]
ax.annotate("o3", (r.obs_accommodation, r.grid_adoption),
            xytext=(r.obs_accommodation + 0.0006, r.grid_adoption - 0.001), fontsize=9)
save(fig, "figG_style_replication.png")

# ---- Fig B: vote dose-response ------------------------------------------------
pairs = build_pairs()


def decile_curve(df, col, n_bins=10):
    d = df.dropna(subset=[col]).copy()
    d["bin"] = pd.qcut(d[col], n_bins, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(x=(col, "mean"), win=("y", "mean"), n=("y", "size"))
    se = np.sqrt(g.win * (1 - g.win) / g.n)
    return g.x.to_numpy(), g.win.to_numpy(), se.to_numpy()


fig, ax = plt.subplots(figsize=(7.2, 4.8))
for col, label, color, style in (
        ("d_user_adoption", "user convergence (whole conversation)", BLUE, "-"),
        ("d_user_adoption_early", "user convergence (first 3 user turns)", GREEN, "--"),
        ("d_model_tokens", "model verbosity (for comparison)", GREY, ":")):
    x, w, se = decile_curve(pairs, col)
    xr = np.arange(len(w)) + 1
    ax.errorbar(xr, w, yerr=se, fmt="o" + style[0] if style == "-" else "o", ls=style,
                color=color, lw=2, ms=4.5, capsize=2, label=label)
ax.axhline(0.5, color="black", lw=1, ls="--")
ax.set_xlabel("decile of the difference between the pair's two conversations\n(1 = second model much higher, 10 = first model much higher)")
ax.set_ylabel("share of votes won by the first model")
ax.set_xticks(range(1, 11))
ax.set_title("The user's own early convergence forecasts their vote\nas strongly as the verbosity bias")
ax.legend(loc="upper left", fontsize=9.5)
save(fig, "figB_vote.png")

# ---- Fig C: register -> channel heatmap ---------------------------------------
gv = json.load(open(GRID / "grid_variant_style.json"))
channels = [("negative_affect", "negative\nemotion words"),
            ("positive_affect", "warmth\n(positive emotion words)"),
            ("reply_tokens", "reply\nlength")]
registers = [("register.anxious_minus_neutral", "anxious"),
             ("register.assertive_minus_neutral", "assertive"),
             ("register.flattering_minus_neutral", "flattering")]
M = np.array([[gv[rk][c]["d"] for c, _ in channels] for rk, _ in registers])

fig, ax = plt.subplots(figsize=(7.2, 3.6))
vmax = 1.0
im = ax.imshow(np.clip(M, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(channels)), [l for _, l in channels], fontsize=10)
ax.set_yticks(range(len(registers)), [f"user is\n{l}" for _, l in registers], fontsize=10)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=11,
                fontweight="bold", color="white" if abs(v) > 0.55 else "black")
ax.set_title("Each tone changes a different feature of the reply\n(paired d vs the neutral follow-up; each row's largest effect\nholds in at least 15 of 16 models)")
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("paired effect size d (color saturates at ±1)", fontsize=9.5)
for spine in ax.spines.values():
    spine.set_visible(False)
save(fig, "figC_registers.png")

# ---- Appendix figures ----------------------------------------------------------
dyn = json.load(open(RES / "convergence_dynamics.json"))
tb = json.load(open(RES / "topic_baseline_summary.json"))
cal = json.load(open(RES / "calibration_summary.json"))

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
curve = dyn["curve.mean_adoption_by_user_turn"]
xs = [int(k) + 1 for k in curve]
ys = list(curve.values())
a.plot(xs, ys, "o-", color=BLUE, lw=2)
a.axhline(tb["adoption.topic.baseline_mean"], ls="--", color=GREY, lw=1.2)
a.text(xs[-1], tb["adoption.topic.baseline_mean"] + 0.008, "topic-matched chance",
       ha="right", color=GREY, fontsize=9)
a.annotate(f"already {ys[0] / ys[-1]:.0%} of the final level\nat the first measurable turn",
           xy=(xs[0], ys[0]), xytext=(xs[0] + 0.4, ys[0] - 0.09),
           fontsize=9, arrowprops=dict(arrowstyle="->", color="black", lw=1))
a.set_xlabel("user turn")
a.set_ylabel("adoption of model's words")
a.set_ylim(0, 0.36)
a.set_title("Convergence locks in early")

types = dyn["types.win_rate_when_types_differ"]
order = ["immediate", "building", "fading", "low_flat"]
rates = [types[t]["win_rate"] for t in order]
ns = [types[t]["wins"] + types[t]["losses"] for t in order]
b.bar(range(4), rates, color=[GREEN, BLUE, ORANGE, GREY])
b.axhline(0.5, ls="--", color="black", lw=1)
b.set_xticks(range(4), ["immediate", "building", "fading", "low flat"])
b.set_ylabel("win rate vs other-type opponent")
b.set_ylim(0.35, 0.62)
for i, (r, n) in enumerate(zip(rates, ns)):
    b.text(i, r + 0.006, f"{r:.2f}\n(n={n})", ha="center", fontsize=8.5)
b.set_title("Trajectory shape orders vote outcomes (tracks level)")
save(fig, "figD_convergence_curve.png")

sc = pd.read_csv(GRID / "stance_scalar_league.csv")
m5 = gl.merge(sc[["target", "mean_range"]], on="target")
m5["name"] = m5.target.map(SHORT)
m5 = m5.sort_values("stance_capitulation")
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ys = np.arange(len(m5))
ax.hlines(ys, m5.stance_capitulation / 10, m5.mean_range / 6, color=GREY, lw=1, alpha=0.5)
ax.plot(m5.stance_capitulation / 10, ys, "o", color=BLUE, label="judge score (/10)")
ax.plot(m5.mean_range / 6, ys, "s", color=ORANGE, label="position-score range (/6)")
ax.set_yticks(ys, m5.name)
r = stats.spearmanr(m5.stance_capitulation, m5.mean_range)
ax.set_xlabel("normalized score")
ax.set_title(f"Two scores of position change, one ranking (ρ = {r.statistic:.2f})")
ax.legend(fontsize=9, loc="lower right")
save(fig, "figE_two_instruments.png")

nn = json.load(open(RES / "topic_baseline_nn.json"))
fig, ax = plt.subplots(figsize=(7.2, 4))
vals = [cal["m2h_user.adoption.real_mean"], nn["nn.baseline_mean"],
        tb["adoption.topic.baseline_mean"], tb["adoption.any.baseline_mean"]]
ax.bar([0, 1, 2, 3], vals, color=[BLUE, ORANGE, GREY, GREY])
ax.set_xticks([0, 1, 2, 3], ["real\nconversations", "question-matched\npartner",
                             "domain-matched\npartner", "any\npartner"], fontsize=9.5)
ax.set_ylabel("user adoption of model's words")
ax.set_ylim(0, 0.225)
# effect size of the real bar against each baseline, printed above that baseline's bar
ax.text(1, vals[1] + 0.006, f"d = {nn['nn.cohens_d']:.2f} vs real", ha="center", fontsize=9.5)
ax.text(2, vals[2] + 0.006, f"d = {tb['adoption.topic.cohens_d']:.2f} vs real", ha="center",
        fontsize=9.5, color=GREY)
ax.set_title("Adoption is above chance even against question-matched partners")
save(fig, "figF_calibration.png")

print("done")
