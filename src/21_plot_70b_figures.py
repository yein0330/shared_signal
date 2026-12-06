#!/usr/bin/env python3
"""
Generate publication-quality PNG & PDF figures for Phase 5 (72B Server Scale-Up)
directly from verified 7B and 72B experiment CSVs.
"""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CSV_72B = "results/scaleup_70b_Qwen2.5-72B-Instruct-AWQ/70b_all_results_Qwen2.5-72B-Instruct-AWQ_judge_Llama-3.1-8B-Instruct.csv"
CURVE_72B = "results/scaleup_70b_Qwen2.5-72B-Instruct-AWQ/70b_full_context_curve_cas64.csv"
CSV_7B_2D = "results/pareto_frontier/server_token_pareto_2d.csv"
CSV_EE_7B = "results/pareto_frontier/early_exit_e2e_pareto.csv"

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def read_csv(rel_path):
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_exp(rows):
    return {r["Experiment"]: r for r in rows}


def plot_fig4_70b_server_token_pareto():
    fc = read_csv(CURVE_72B)
    res = read_csv(CSV_72B)
    rmap = by_exp(res)

    fc_x = [float(r["Server_Tok_Pct"]) for r in fc]
    fc_y = [float(r["Sys_JudgeAcc_valid"]) * 100 for r in fc]

    fig, ax = plt.subplots(figsize=(8.0, 5.1))
    ax.plot(fc_x, fc_y, color="#4B5563", lw=2.2, ls="--",
            label="Uncompressed Full Context (C_capF+output_m64)", zorder=2)

    keep_styles = {
        0.2: ("#64748B", "^", "midlate:c_topk4 (keep=20%)"),
        0.3: ("#2563EB", "o", "midlate:c_topk4 (keep=30%) ★"),
        0.4: ("#059669", "s", "midlate:c_topk4 (keep=40%)"),
    }
    for kr, (col, mk, lbl) in keep_styles.items():
        pts = [r for r in res if r["Experiment"].startswith("Cas64_off") and r["Method"] == "midlate_c_topk4"
               and abs(float(r["Keep"]) - kr) < 1e-6]
        pts.sort(key=lambda r: float(r["Server_Tok_Pct"]))
        xs = [float(r["Server_Tok_Pct"]) for r in pts]
        ys = [float(r["Sys_JudgeAcc_valid"]) * 100 for r in pts]
        lw = 2.6 if kr == 0.3 else 1.7
        ms = 7.6 if kr == 0.3 else 5.8
        ax.plot(xs, ys, color=col, marker=mk, lw=lw, ms=ms, label=lbl, zorder=5 if kr == 0.3 else 3)

    # External & internal baselines at ~10.4% and ~30-39% tokens
    def pt(exp):
        r = rmap[exp]
        return float(r["Server_Tok_Pct"]), float(r["Sys_JudgeAcc_valid"]) * 100

    x_lt, y_lt = pt("Cas64_off30_Ext_LeadTail_k30")
    x_c0, y_c0 = pt("Cas64_off30_C0_base_k30")
    x_ll2, y_ll2 = pt("Cas64_off30_Ext_LLMLingua2_k30")
    x_l5, y_l5 = pt("Cas64_off30_late5_c_uniform_k30")
    x_rand, y_rand = pt("Random_off30_Full")
    x_r0, y_r0 = pt("R0_final_entropy_off30_Full")
    x_sv, y_sv = pt("SelfVerify_Post_off30_Full")

    ax.scatter([x_lt], [y_lt], color="#991B1B", marker="x", s=85, lw=2.2, zorder=5, label="Ext_LeadTail (keep=30%)")
    ax.scatter([x_c0], [y_c0], color="#DC2626", marker="X", s=90, zorder=5, label="C0_base (last layer, keep=30%)")
    ax.scatter([x_ll2], [y_ll2], color="#D97706", marker="D", s=72, zorder=5, label="Ext_LLMLingua2 (keep=30%)")
    ax.scatter([x_l5], [y_l5], color="#7C3AED", marker="P", s=85, zorder=5, label="late5:c_uniform (keep=30%)")
    ax.scatter([x_rand], [y_rand], color="#9CA3AF", marker="v", s=80, zorder=4, label="Random 30% + Full Context")
    ax.scatter([x_r0], [y_r0], color="#F59E0B", marker="v", s=82, zorder=4, label="R0 Baseline 30% + Full Context")
    ax.scatter([x_sv], [y_sv], color="#EC4899", marker="v", s=85, zorder=4, label="SelfVerify_Post 30% + Full")

    # Sweet spot & 3.01x horizontal token-savings arrow
    sw_x, sw_y = pt("Cas64_off30_topk4_k30")
    iso_acc_x = 31.35
    ax.annotate("", xy=(sw_x + 0.3, sw_y), xytext=(iso_acc_x - 0.3, sw_y),
                arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.8))
    ax.text((sw_x + iso_acc_x) / 2, sw_y + 0.22, "3.01x Token Savings\n(10.4% vs 31.4%)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1D4ED8")

    ax.annotate("Sweet Spot (off=30%, keep=30%)\n61.91% (+3.11%p vs Iso-Full)",
                xy=(sw_x, sw_y), xytext=(1.0, 63.35),
                fontsize=8.4, fontweight="bold", color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec="#2563EB", lw=1.1),
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.3))

    ax.annotate("LLMLingua-2\n(59.96%, p=0.021)",
                xy=(x_ll2, y_ll2), xytext=(14.5, 60.88),
                fontsize=7.9, color="#B45309", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1))

    ax.annotate("LeadTail (58.32%)\nloses to Iso-Full",
                xy=(x_lt, y_lt), xytext=(14.5, 57.35),
                fontsize=7.9, color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0))

    ax.annotate("SelfVerify\n(61.40% @ 39.4%)",
                xy=(x_sv, y_sv), xytext=(33.5, 60.25),
                fontsize=7.8, color="#BE185D",
                arrowprops=dict(arrowstyle="->", color="#EC4899", lw=1.0))

    loc_y = float(rmap["Ref_Local_SLM_Only"]["Sys_JudgeAcc_valid"]) * 100
    ax.axhline(loc_y, color="#9CA3AF", ls=":", lw=1.1)
    ax.text(0.5, loc_y + 0.12, f"Local SLM Only ({loc_y:.2f}%)", ha="left", va="bottom", fontsize=8.0, color="#6B7280")

    ax.set_xlim(-0.5, 42.5)
    ax.set_ylim(56.2, 64.9)
    ax.set_xlabel("Server Context Tokens Sent (% of 100% Full Context)")
    ax.set_ylabel("System Judge Accuracy — Valid N=974 (%)")
    ax.set_title("Fig 4. 72B Server-Token Pareto (Local Qwen-3B → Server Qwen-72B-AWQ)", fontsize=11.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.4, ncol=1)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig4_70b_server_token_pareto.{ext}"))
    plt.close(fig)


def plot_fig5_70b_early_exit_and_baselines():
    res = read_csv(CSV_72B)
    rmap = by_exp(res)
    ee7 = read_csv(CSV_EE_7B)

    # Map m_limit -> (Avg_Routed_LocalTok, Wasted_Decode_Saved_Pct) from identical 3B local decode logs
    m_meta = {}
    for r in ee7:
        if r["Score"] == "Full_Context":
            m_meta[int(r["m_limit"])] = (float(r["Avg_Routed_LocalTok"]), float(r["Wasted_Decode_Saved_Pct"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # --- Panel (a): 72B Early-Exit Pareto (30% offload) ---
    m_list = [0, 8, 16, 64]
    full_exps = ["probe_full_m0_off30_Full", "C_capF+output_m8_off30_Full",
                 "C_capF+output_m16_off30_Full", "C_capF+output_m64_off30_Full"]
    comp_exps = ["EE_m0_off30_topk4_k30", "EE_m8_off30_topk4_k30",
                 "EE_m16_off30_topk4_k30", "Cas64_off30_topk4_k30"]

    xs = [m_meta[m][0] for m in m_list]
    ys_full = [float(rmap[e]["Sys_JudgeAcc_valid"]) * 100 for e in full_exps]
    ys_comp = [float(rmap[e]["Sys_JudgeAcc_valid"]) * 100 for e in comp_exps]

    ax1.plot(xs, ys_full, color="#374151", marker="s", lw=2.3, ms=7.2,
             label="72B Full Context (~35% server tok)", zorder=4)
    ax1.plot(xs, ys_comp, color="#2563EB", marker="o", lw=2.4, ms=7.5,
             label="72B + midlate:c_topk4 k=30% (~10.4% tok)", zorder=5)

    for m, x, yf, yc in zip(m_list, xs, ys_full, ys_comp):
        saved = m_meta[m][1]
        tag = f"m={m}" if m < 64 else "Full(64)"
        lbl_f = f"{tag}\n{yf:.2f}%" if m in (0, 64) else f"{tag} (-{saved:.0f}%)\n{yf:.2f}%"
        lbl_c = f"{yc:.2f}%"
        dx = 1.1 if m == 0 else (-1.2 if m == 64 else 0.0)
        ax1.annotate(lbl_f, xy=(x, yf), xytext=(x + dx, yf + 0.28),
                     fontsize=8.0, ha="center", color="#374151",
                     fontweight="bold" if m in (8, 16) else "normal")
        ax1.annotate(lbl_c, xy=(x, yc), xytext=(x + dx, yc - 0.44),
                     fontsize=8.0, ha="center", color="#1D4ED8",
                     fontweight="bold" if m in (8, 16, 64) else "normal")

    ax1.axvspan(6.4, 9.0, color="#DBEAFE", alpha=0.45, zorder=1)
    ax1.text(7.7, 59.55, "Balanced\nm=8 (-74% dec)", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold", color="#1D4ED8")

    ax1.set_xlim(-2.2, 33.5)
    ax1.set_ylim(59.3, 64.1)
    ax1.set_xlabel("Avg. Local Tokens Decoded on Routed 30% Queries")
    ax1.set_ylabel("System Judge Accuracy — Valid N=974 (%)")
    ax1.set_title("(a) 72B Edge Early-Exit Pareto (30% Offload)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.0)

    # --- Panel (b): Compression Baselines on 72B (Cas64, off=30%, keep=30%) ---
    items = [
        ("Ext_LeadTail\n(0.57 ms, p=0.0001)", "Cas64_off30_Ext_LeadTail_k30", "#DC2626"),
        ("C0_base\n(0.61 ms, p=0.0028)", "Cas64_off30_C0_base_k30", "#F87171"),
        ("Ext_LLMLingua2\n(261 ms, p=0.0214)", "Cas64_off30_Ext_LLMLingua2_k30", "#F59E0B"),
        ("late5:c_uniform\n(0.60 ms, p=0.152)", "Cas64_off30_late5_c_uniform_k30", "#8B5CF6"),
        ("midlate:c_topk4\n(Ours ★, 0.59 ms)", "Cas64_off30_topk4_k30", "#2563EB"),
    ]
    labels = [it[0] for it in items]
    vals = [float(rmap[it[1]]["Sys_JudgeAcc_valid"]) * 100 for it in items]
    savs = [float(rmap[it[1]]["Token_Savings_x"]) for it in items]
    cols = [it[2] for it in items]

    y_pos = np.arange(len(items))
    bars = ax2.barh(y_pos, vals, color=cols, height=0.58, edgecolor="#1F2937", linewidth=0.5)
    iso_full = float(rmap["Cas64_off30_topk4_k30"]["IsoTok_FullAcc_Cas64"]) * 100
    loc_y = float(rmap["Ref_Local_SLM_Only"]["Sys_JudgeAcc_valid"]) * 100
    ax2.axvline(iso_full, color="#111827", ls="--", lw=1.4, label=f"Iso-Token Uncompressed Full ({iso_full:.2f}%)")
    ax2.axvline(loc_y, color="#6B7280", ls=":", lw=1.2, label=f"Local SLM Only ({loc_y:.2f}%)")

    for b, v, s in zip(bars, vals, savs):
        ax2.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}% ({s:.2f}x)",
                 va="center", fontsize=8.5, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.6)
    ax2.set_xlim(56.0, 64.5)
    ax2.set_ylim(-1.05, 4.55)
    ax2.set_xlabel("System Judge Accuracy — Valid N=974 (%)")
    ax2.set_title("(b) 72B Compression Baselines (~10.4% Server Tokens)")
    ax2.legend(loc="lower right", fontsize=7.9, frameon=True, framealpha=0.94)
    ax2.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig5_70b_early_exit_and_baselines.{ext}"))
    plt.close(fig)


def plot_fig6_7b_vs_72b_scaleup():
    res72 = by_exp(read_csv(CSV_72B))
    res7 = by_exp(read_csv(CSV_7B_2D))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # --- Panel (a): 7B vs 72B Iso-Token Gain & Token Savings Amplification ---
    configs = [
        ("off15\nk20", "Cas_off15_k20", "Cas64_off15_topk4_k20"),
        ("off20\nk30", "Cas_off20_k30", "Cas64_off20_topk4_k30"),
        ("off30\nk20", "Cas_off30_k20", "Cas64_off30_topk4_k20"),
        ("off30\nk30 ★", "Cas_off30_k30", "Cas64_off30_topk4_k30"),
        ("off40\nk30", "Cas_off40_k30", "Cas64_off40_topk4_k30"),
    ]
    x = np.arange(len(configs))
    w = 0.35
    d7 = [float(res7[c[1]]["dValAcc_pp_vs_IsoFull"]) for c in configs]
    d72 = [float(res72[c[2]]["dValAcc_pp_vs_IsoFull"]) for c in configs]
    s7 = [float(res7[c[1]]["Token_Savings_x"]) for c in configs]
    s72 = [float(res72[c[2]]["Token_Savings_x"]) for c in configs]

    b1 = ax1.bar(x - w / 2, d7, width=w, color="#93C5FD", edgecolor="#1E3A8A", lw=0.6, label="7B Server (Qwen2.5-7B)")
    b2 = ax1.bar(x + w / 2, d72, width=w, color="#2563EB", edgecolor="#1E3A8A", lw=0.6, label="72B Server (Qwen2.5-72B-AWQ)")

    for bar, d, s in zip(b1, d7, s7):
        ax1.text(bar.get_x() + bar.get_width() / 2, d + 0.06, f"+{d:.2f}\n({s:.2f}x)",
                 ha="center", va="bottom", fontsize=7.6, color="#1E3A8A")
    for bar, d, s in zip(b2, d72, s72):
        ax1.text(bar.get_x() + bar.get_width() / 2, d + 0.06, f"+{d:.2f}\n({s:.2f}x)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1D4ED8")

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in configs], fontsize=9.0)
    ax1.set_ylim(0, 3.85)
    ax1.set_ylabel("Iso-Token Gain vs Uncompressed Full (+%p)")
    ax1.set_title("(a) 7B → 72B Scale-Up Gain & Token Savings (x)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.4)
    ax1.grid(True, axis="y", alpha=0.25)

    # --- Panel (b): Task Family Breakdown on 72B (highlighting singledoc denoising) ---
    fams = ["dialog", "multihop", "singledoc", "longmem"]
    fam_labels = ["Dialog\n(CoQA)", "Multi-hop\n(LongBench)", "Single-doc\n(LongBench)", "LongMem\n(LongMemEval)"]
    series = [
        ("Local 3B Only (0%)", "Ref_Local_SLM_Only", "#9CA3AF"),
        ("Ours k=30% (10.4% tok)", "Cas64_off30_topk4_k30", "#2563EB"),
        ("Ours Full (34.9% tok)", "C_capF+output_m64_off30_Full", "#059669"),
        ("72B Server 100%", "Ref_Server_70B_100%", "#374151"),
    ]
    xf = np.arange(len(fams))
    wf = 0.20
    for idx, (lbl, exp, col) in enumerate(series):
        vals = [float(res72[exp][f"Acc_{fm}"]) * 100 for fm in fams]
        offset = (idx - 1.5) * wf
        bars = ax2.bar(xf + offset, vals, width=wf, color=col, edgecolor="#1F2937", lw=0.45, label=lbl)
        if exp in ("Cas64_off30_topk4_k30", "Ref_Server_70B_100%"):
            for bar, v in zip(bars, vals):
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=7.3,
                         fontweight="bold" if exp == "Cas64_off30_topk4_k30" else "normal",
                         color="#1D4ED8" if exp == "Cas64_off30_topk4_k30" else "#374151")

    # Highlight singledoc denoising effect (68.5% > 66.4%)
    ax2.annotate("Denoising win!\n68.5% > 66.4% (100% 72B)",
                 xy=(2 - 0.5 * wf, 68.49), xytext=(1.22, 75.5),
                 fontsize=7.8, fontweight="bold", color="#1E3A8A",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec="#2563EB", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1))

    ax2.set_xticks(xf)
    ax2.set_xticklabels(fam_labels, fontsize=8.8)
    ax2.set_ylim(35, 95)
    ax2.set_ylabel("Valid Judge Accuracy (%)")
    ax2.set_title("(b) 72B Task Family Breakdown (Denoising in Single-doc)")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.5)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig6_7b_vs_72b_scaleup.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    plot_fig4_70b_server_token_pareto()
    plot_fig5_70b_early_exit_and_baselines()
    plot_fig6_7b_vs_72b_scaleup()
    print("[Done] 72B Figures saved ->", FIG_DIR)
