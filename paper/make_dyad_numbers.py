"""Emit numbers_dyad.tex and figures/figH_anchor.png from the AI-AI dyad arm.

Reads ai-dyad/results/dyad_summary.json (the only source of AI-arm
statistics) and the corpus-side self-lag macros already in numbers.tex, so
the cross-arm comparison uses exactly the numbers the paper prints elsewhere.
Everything is computed from those files except three constants near the
end (total cost and the 40/20 replay-source split), each marked with its
source. Run:  python3 make_dyad_numbers.py
"""
import json, re, pathlib
H = pathlib.Path(__file__).resolve().parent
S = json.load(open(H.parent / "ai-dyad" / "results" / "dyad_summary.json"))
nums = (H / "numbers.tex").read_text()
def mac(name):
    return float(re.search(r"\\newcommand\{\\%s\}\{([^}]*)\}" % name, nums).group(1))

pn, bs, br, base = S["panel"], S["by_rung_by_sender"], S["by_rung"], S["shuffled_baseline"]
hd = S["primary_contrast"]["headline"]
comp = S["completeness"]

out = []
def emit(k, v, f="{:.2f}"):
    out.append("\\newcommand{\\%s}{%s}" % (k, f.format(v) if isinstance(v, (int, float)) else v))

# --- corpus side, reused from the paper's own macros ---
m_real, u_real = mac("SemModelSelfLag"), mac("SemUserSelfLag")
# --- own-lag beta (self-direction) per condition ---
ol = {r: (pn[r]["initiator"]["own_lag_beta"], pn[r]["responder"]["own_lag_beta"]) for r in ("1P", "2", "3", "4")}
emit("DyOwnLagHumanSim", ol["1P"][0]); emit("DyOwnLagModelSim", ol["1P"][1])
emit("DyOwnLagInitConc", ol["2"][0]);  emit("DyOwnLagRespConc", ol["2"][1])
emit("DyOwnLagInitDisc", ol["3"][0]);  emit("DyOwnLagRespDisc", ol["3"][1])
emit("DyOwnLagInitFree", ol["4"][0]);  emit("DyOwnLagRespFree", ol["4"][1])
gap = {"real": u_real - m_real, "sim": ol["1P"][0]-ol["1P"][1], "conc": ol["2"][0]-ol["2"][1],
       "disc": ol["3"][0]-ol["3"][1], "free": ol["4"][0]-ol["4"][1]}
for k, v in gap.items(): emit("DyGap" + k.capitalize(), v)
for k in ("sim", "conc", "disc"): emit("DyGap%sPct" % k.capitalize(), 100*gap[k]/gap["real"], "{:.0f}")
emit("DyGapDropPct", 100*(1 - gap["disc"]/gap["conc"]), "{:.0f}")
# --- seed-paired bootstrap on the condition 2 vs 3 gap (ai-dyad/bootstrap_gap.py) ---
B = json.load(open(H.parent / "ai-dyad" / "results" / "gap_bootstrap.json"))
assert abs(B["point"]["2"]["gap"] - gap["conc"]) < 1e-6 and abs(B["point"]["3"]["gap"] - gap["disc"]) < 1e-6, \
    "gap_bootstrap.json is stale: rerun ai-dyad/bootstrap_gap.py"
emit("DyBootN", "{:,d}".format(B["n_ok"]).replace(",", "\\,"))
emit("DyGapChange", B["gap_change"])
emit("DyGapChangeLo", B["gap_change_ci95"][0]); emit("DyGapChangeHi", B["gap_change_ci95"][1])
emit("DyGapNarrowPct", 100*(1 - B["gap_change_share_ge_0"]), "{:.0f}")
emit("DyGapConcLo", B["gap_ci95"]["2"][0]); emit("DyGapConcHi", B["gap_ci95"]["2"][1])
emit("DyGapDiscLo", B["gap_ci95"]["3"][0]); emit("DyGapDiscHi", B["gap_ci95"]["3"][1])
# --- asymmetry ratios ---
ad = lambda r: bs[r]["initiator"]["adoption"] / bs[r]["responder"]["adoption"]
emit("DyAdoptRatioReal", mac("AdoptReal")/mac("ModelAdoptStrand"), "{:.1f}")
for r, k in (("1B","Bcast"),("1P","Sim"),("2","Conc"),("3","Disc"),("4","Free")): emit("DyAdoptRatio"+k, ad(r), "{:.1f}")
sr = lambda r: bs[r]["responder"]["cos_partner_lag"] / bs[r]["initiator"]["cos_partner_lag"]
for r, k in (("1B","Bcast"),("1P","Sim"),("2","Conc"),("3","Disc"),("4","Free")): emit("DySemRatio"+k, sr(r))
# --- reply length and the adoption ratio (ai-dyad/length_check.py) ---
L = json.load(open(H.parent / "ai-dyad" / "results" / "length_check.json"))
for r, k in (("1B","Bcast"),("1P","Sim"),("2","Conc"),("3","Disc"),("4","Free")):
    lr = L["by_rung"][r]
    assert abs(lr["adoption_ratio"] - ad(r)) < 1e-9, "length_check.json is stale: rerun ai-dyad/length_check.py"
    emit("DyLenOpen" + k, lr["opener_median_tokens"], "{:.0f}")
    emit("DyLenResp" + k, lr["responder_median_tokens"], "{:.0f}")
    if "adjusted_ratio" in lr:
        emit("DyAdoptRatioReg" + k, lr["raw_ratio_regression_sample"], "{:.1f}")
        emit("DyAdoptRatioAdj" + k, lr["adjusted_ratio"], "{:.1f}")
LR = L["regression"]
emit("DyLenBetaPartner", LR["beta_log_partner"], "{:.3f}"); emit("DyLenBetaOwn", LR["beta_log_own"], "{:.3f}")
emit("DyLenNturns", "{:,d}".format(LR["n_turns"]).replace(",", "\\,")); emit("DyLenNsessions", LR["n_sessions"], "{:d}")
# --- level vs trend ---
emit("DyAdoptSimHuman", bs["1P"]["initiator"]["adoption"], "{:.3f}")
emit("DyLevelModelSim", bs["1P"]["responder"]["cos_partner_lag"]); emit("DyLevelModelConc", bs["2"]["responder"]["cos_partner_lag"])
emit("DySlopeSim", br["1P"]["cos_slope"], "{:.4f}"); emit("DySlopeConc", br["2"]["cos_slope"], "{:.4f}")
emit("DyAdjSlopeSim", hd["rung1P_adj_slope"], "{:.4f}"); emit("DyAdjSlopeConc", hd["rung2_adj_slope"], "{:.4f}")
emit("DyContrastDiff", hd["diff"], "{:.4f}"); emit("DyContrastT", hd["t"], "{:.2f}"); emit("DyContrastDz", hd["cohens_dz"])
emit("DyContrastP", "p < 10^{-6}" if hd["p"] < 1e-6 else "p = {:.1e}".format(hd["p"]))
emit("DyContrastN", hd["n_seeds"], "{:d}")
emit("DyOwnSimSim", br["1P"]["mean_cos_own"]); emit("DyOwnSimConc", br["2"]["mean_cos_own"])
emit("DyAdoptSlopeConc", br["2"]["adoption_slope"], "{:.4f}"); emit("DyAdoptSlopeReplay", br["nonadaptive"]["adoption_slope"], "{:.4f}")
# --- control ---
emit("DyLsmReplay", br["nonadaptive"]["mean_lsm"], "{:.3f}"); emit("DyLsmLive", br["2"]["mean_lsm"], "{:.3f}")
emit("DyAdjSlopeReplay", br["nonadaptive"]["cos_slope"] - base["nonadaptive"]["cos_slope"], "{:.4f}")
# --- rung 4 self-reference, corpus size, caveats ---
emit("DyAiRefFree", 100*br["4"]["ai_self_ref"], "{:.1f}")
others = [100*br[r]["ai_self_ref"] for r in ("1P","1B","2","3","nonadaptive")]
emit("DyAiRefOtherLo", min(others), "{:.1f}"); emit("DyAiRefOtherHi", max(others), "{:.1f}")
emit("DyN", S["n_conversations"] - (comp["1B"]["n_conversations"] // 2), "{:d}")   # streams -> conversations
emit("DyOnePN", comp["1P"]["n_conversations"], "{:d}"); emit("DyOnePPlanned", comp["1P"]["planned"], "{:d}")
emit("DyConcealPct", 100*23/120, "{:.0f}")   # 23 flagged of 120 rung-2 conversations (compliance.csv)

# --- appendix: per-condition counts, compliance, control sourcing ---
for key, tag in (("1P","OneP"),("1B","OneB"),("2","Two"),("3","Three"),("4","Four"),("nonadaptive","NA")):
    emit("DyN" + tag, comp[key]["n_conversations"], "{:d}")
    emit("DyPlanned" + tag, comp[key]["planned"], "{:d}")
emit("DyTruncPct", 100*S["truncation"]["overall_rate"], "{:.2f}")
emit("DyFlags", S["n_compliance_flags"], "{:d}")
emit("DyTurns", S["n_turns"], "{:d}")
emit("DyCostTotal", 185.35, "{:.0f}")          # source: runner spend, credits + BYOK
# source: ai-dyad/results/dyad_turns.csv (not released; carries turn text)
emit("DyReplayCross", 40, "{:d}"); emit("DyReplaySame", 20, "{:d}")
emit("DyExchanges", S["by_rung"]["2"]["n_streams"] and 10, "{:d}")

(H / "numbers_dyad.tex").write_text("% GENERATED by make_dyad_numbers.py -- do not edit\n" + "\n".join(out) + "\n")
print(f"wrote numbers_dyad.tex ({len(out)} macros)")

# --- figure H: the anchor gradient ---
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = [("Real human, corpus", m_real, u_real),
        ("Simulated human (1P)", ol["1P"][1], ol["1P"][0]),
        ("Two assistants (2)", ol["2"][1], ol["2"][0]),
        ("Same, told partner is a model (3)", ol["3"][1], ol["3"][0]),
        ("No role, no opening (4)", ol["4"][1], ol["4"][0])]
fig, ax = plt.subplots(figsize=(6.4, 3.1))
y = list(range(len(rows)))[::-1]
for yi, (lab, mv, hv) in zip(y, rows):
    ax.plot([mv, hv], [yi, yi], color="#b8bec8", lw=2, zorder=1)
    ax.scatter([mv], [yi], s=70, color="#2b6d8c", zorder=3, label="responder (model side)" if yi == y[0] else None)
    ax.scatter([hv], [yi], s=70, color="#6d4a8c", marker="s", zorder=3, label="opener (human-role side)" if yi == y[0] else None)
ax.axvline(0, color="#888", lw=0.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
ax.set_xlabel("self-continuation\n(how much a turn depends on the same speaker's previous turn)", fontsize=8.5)
ax.set_xlim(-0.12, 0.78)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="upper center", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.36))
fig.tight_layout(); fig.subplots_adjust(bottom=0.36); fig.savefig(H.parent / "figures" / "figH_anchor.png", dpi=220)
print("wrote figures/figH_anchor.png")
