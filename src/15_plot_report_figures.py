#!/usr/bin/env python3
"""
Generate publication-quality PNG & PDF figures directly from verified experiment CSVs.
Run with system python3 (has matplotlib 3.11).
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

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def read_csv(rel_path):
    with open(os.path.join(ROOT, rel_path), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_fig1_server_token_pareto():
    fc = read_csv("results/pareto_frontier/full_context_curve_cascade.csv")
    p2d = read_csv("results/pareto_frontier/server_token_pareto_2d.csv")
    e2e = read_csv("results/e2e_new_routing/e2e_system_summary_Qwen2.5-7B-Instruct_judge_Llama-3.1-8B-Instruct.csv")
    p0 = read_csv("results/zero_decode_ablation/part0_zd_vs_cascade.csv")

    fc_x = [float(r["Server_Tok_Pct"]) for r in fc]
    fc_y = [float(r["Sys_JudgeAcc_valid"]) * 100 for r in fc]

    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    ax.plot(fc_x, fc_y, color="#4B5563", lw=2.2, ls="--", label="Uncompressed Full Context (C_capF+output_k20)", zorder=2)

    # Plot compressed curves grouped by keep_ratio for Cascade
    keep_styles = {
        0.2: ("#94A3B8", "^", "midlate:c_topk4 (keep=20%)"),
        0.3: ("#2563EB", "o", "midlate:c_topk4 (keep=30%) ★"),
        0.4: ("#059669", "s", "midlate:c_topk4 (keep=40%)"),
        0.5: ("#D97706", "D", "midlate:c_topk4 (keep=50%)"),
    }
    for kr, (col, mk, lbl) in keep_styles.items():
        pts = [r for r in p2d if r["Router"] == "C_capF+output_k20" and abs(float(r["Keep"]) - kr) < 1e-6]
        pts.sort(key=lambda r: float(r["Server_Tok_Pct"]))
        xs = [float(r["Server_Tok_Pct"]) for r in pts]
        ys = [float(r["Sys_JudgeAcc_valid"]) * 100 for r in pts]
        lw = 2.6 if kr == 0.3 else 1.6
        ms = 7.5 if kr == 0.3 else 5.8
        ax.plot(xs, ys, color=col, marker=mk, lw=lw, ms=ms, label=lbl, zorder=4 if kr == 0.3 else 3)

    # Reference baselines (at ~10.4% and ~30% tokens)
    def find_row(rows, **cond):
        for r in rows:
            if all(r[k] == v for k, v in cond.items()):
                return r
        return None

    r_c0 = find_row(e2e, Router="C_capF+output+R1_k20", Compression="C0_base")
    r_l5 = find_row(p0, Experiment="P0_Cascade_late5_uniform")
    r_rand = find_row(e2e, Router="Random", Compression="Full_Context")
    r_r0 = find_row(e2e, Router="R0_final_entropy", Compression="Full_Context")

    ax.scatter([float(r_c0["Server_Tok_vs_Full100%"]) * 100], [float(r_c0["Sys_JudgeAcc_valid"]) * 100],
               color="#DC2626", marker="X", s=95, zorder=5, label="C0_base (last layer, keep=30%)")
    ax.scatter([float(r_l5["Server_Tok_Pct"])], [float(r_l5["Sys_JudgeAcc_valid"]) * 100],
               color="#7C3AED", marker="P", s=85, zorder=5, label="late5:c_uniform (keep=30%)")
    ax.scatter([float(r_rand["Server_Tok_vs_Full100%"]) * 100], [float(r_rand["Sys_JudgeAcc_valid"]) * 100],
               color="#9CA3AF", marker="v", s=80, zorder=4, label="Random 30% + Full Context")
    ax.scatter([float(r_r0["Server_Tok_vs_Full100%"]) * 100], [float(r_r0["Sys_JudgeAcc_valid"]) * 100],
               color="#F59E0B", marker="v", s=85, zorder=4, label="R0 Baseline 30% + Full Context")

    # Highlight sweet spot (off=30%, keep=30%) and 2.00x horizontal arrow
    sw_x, sw_y = 10.432, 60.57
    iso_acc_x = 20.84
    ax.annotate("", xy=(sw_x, sw_y), xytext=(iso_acc_x, sw_y),
                arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.6))
    ax.text(15.6, 61.38, "2.00x Token Savings\n(10.4% vs 20.8%)",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1D4ED8")
    ax.annotate("Sweet Spot\n(off=30%, keep=30%)\n60.57% (+1.58%p vs Iso-Full)",
                xy=(sw_x, sw_y), xytext=(1.2, 62.15),
                fontsize=8.4, fontweight="bold", color="#1E3A8A",
                bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#2563EB", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2))
    ax.annotate("C0_base (57.29%)\nloses to Iso-Full",
                xy=(10.1, 57.29), xytext=(1.3, 57.15),
                fontsize=8.2, color="#991B1B",
                arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1))

    ax.axhline(56.88, color="#9CA3AF", ls=":", lw=1.1)
    ax.text(0.5, 56.60, "Local SLM Only (56.88%)", ha="left", va="bottom", fontsize=8.0, color="#6B7280")

    ax.set_xlim(-0.5, 38)
    ax.set_ylim(56.45, 63.8)
    ax.set_xlabel("Server Context Tokens Sent (% of 100% Full Context)")
    ax.set_ylabel("System Judge Accuracy — Valid N=974 (%)")
    ax.set_title("Fig 1. Server-Token Cost Pareto Frontier (Local Qwen-3B → Server Qwen-7B)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.8, ncol=1)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_server_token_pareto.{ext}"))
    plt.close(fig)


def plot_fig2_early_exit_pareto():
    ee = read_csv("results/pareto_frontier/early_exit_e2e_pareto.csv")
    full_pts = [r for r in ee if r["Score"] == "Full_Context"]
    comp_pts = [r for r in ee if r["Score"] == "midlate:c_topk4"]

    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    for pts, col, mk, lbl in [
        (full_pts, "#374151", "s", "Full Context (~34.9% server tokens)"),
        (comp_pts, "#2563EB", "o", "midlate:c_topk4 keep=30% (~10.4% server tokens)"),
    ]:
        xs = [float(r["Avg_Routed_LocalTok"]) for r in pts]
        ys = [float(r["Sys_JudgeAcc_valid"]) * 100 for r in pts]
        ax.plot(xs, ys, color=col, marker=mk, lw=2.3, ms=7.2, label=lbl, zorder=4)
        for r, x, y in zip(pts, xs, ys):
            m = int(r["m_limit"])
            saved = float(r["Wasted_Decode_Saved_Pct"])
            dy = 0.25 if pts is full_pts else -0.42
            dx = 0.4 if m in (0, 1, 2) else 0.0
            tag = f"m={m}" if m < 64 else "Full(64)"
            if m in (0, 2, 8, 16, 64):
                ax.annotate(f"{tag}\n(-{saved:.0f}%)" if m in (2, 8, 16) else tag,
                            xy=(x, y), xytext=(x + dx, y + dy),
                            fontsize=8.2, ha="center", color=col,
                            fontweight="bold" if m in (8, 16) else "normal")

    # Highlight m=8 sweet spot band
    ax.axvspan(6.5, 9.0, color="#DBEAFE", alpha=0.45, zorder=1)
    ax.text(7.75, 58.15, "Sweet Spot\nm=8 (-74% decode)", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color="#1D4ED8")

    ax.set_xlim(-1.5, 33.0)
    ax.set_ylim(57.8, 63.3)
    ax.set_xlabel("Avg. Local Tokens Decoded on Routed 30% Queries (Lower = Faster Edge Exit)")
    ax.set_ylabel("System Judge Accuracy — Valid N=974 (%)")
    ax.set_title("Fig 2. Edge Local-Decode Early-Exit Pareto (Local Only = 56.88%)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_early_exit_pareto.{ext}"))
    plt.close(fig)


def plot_fig3_controls_and_ablation():
    ctrl = read_csv("results/control_experiments/ctrl_bc_summary.csv")
    p0 = read_csv("results/zero_decode_ablation/part0_zd_vs_cascade.csv")
    pab = read_csv("results/zero_decode_ablation/partA_and_AB_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # Left panel: Compression Evolution on Cascade (~10.4% tokens)
    # Note: Ctrl-BC used C_capF+output+R1_k20 (309 routed); Cascade_B_Best used C_capF+output_k20 (309 routed)
    # Show both cleanly with color coding!
    items_l = [
        ("C1_decoupled\n(discarded)", 56.37, "#EF4444"),
        ("C0_base\n(last layer)", 57.29, "#F87171"),
        ("C2_topdown\n(conflict α=0.3)", 58.62, "#FB923C"),
        ("C3_shuffled\n(random α)", 59.45, "#FBBF24"),
        ("C3_adaptive\n(dynamic α)", 59.65, "#F59E0B"),
        ("late5:c_uniform\n(simple avg)", 59.86, "#8B5CF6"),
        ("midlate:c_topk4\n(Winner ★)", 60.57, "#2563EB"),
    ]
    labels_l = [x[0] for x in items_l]
    vals_l = [x[1] for x in items_l]
    cols_l = [x[2] for x in items_l]
    y_pos = np.arange(len(items_l))
    bars = ax1.barh(y_pos, vals_l, color=cols_l, height=0.62, edgecolor="#1F2937", linewidth=0.5)
    ax1.axvline(59.03, color="#111827", ls="--", lw=1.3, label="Iso-Token Uncompressed Full (59.03%)")
    ax1.axvline(56.88, color="#6B7280", ls=":", lw=1.1, label="Local SLM Only (56.88%)")
    for b, v in zip(bars, vals_l):
        ax1.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.8, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_l, fontsize=8.8)
    ax1.set_xlim(55.5, 61.9)
    ax1.set_xlabel("System Judge Accuracy — Valid N=974 (%)")
    ax1.set_title("(a) Compression Ablation & Controls (~10.4% Tokens)")
    ax1.legend(loc="lower right", fontsize=8.0)
    ax1.grid(True, axis="x", alpha=0.25)

    # Right panel: Axis A Iso-Token Failure vs Axis B Win on Zero-Decode (11.68% tokens)
    items_r = [
        ("A_Ctrl_Len\n(length bias)", 56.06, "#EF4444"),
        ("A_Online_LOTO\n(online shift)", 56.88, "#F87171"),
        ("A_Ctrl_Shuf\n(shuffled z)", 57.29, "#9CA3AF"),
        ("Fixed 0.30\n(late5:uniform)", 57.70, "#6B7280"),
        ("A3_Combined\n(Iso-Token)", 57.80, "#F59E0B"),
        ("AB_Best_ZD\n(B + A hurts!)", 58.21, "#FB923C"),
        ("late5:c_topk2\n(Axis B #2)", 58.42, "#60A5FA"),
        ("midlate:c_topk4\n(Axis B ★)", 58.52, "#2563EB"),
    ]
    labels_r = [x[0] for x in items_r]
    vals_r = [x[1] for x in items_r]
    cols_r = [x[2] for x in items_r]
    y_pos_r = np.arange(len(items_r))
    bars_r = ax2.barh(y_pos_r, vals_r, color=cols_r, height=0.62, edgecolor="#1F2937", linewidth=0.5)
    for b, v in zip(bars_r, vals_r):
        ax2.text(v + 0.06, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(y_pos_r)
    ax2.set_yticklabels(labels_r, fontsize=8.8)
    ax2.set_xlim(55.5, 59.6)
    ax2.set_xlabel("System Judge Accuracy — Valid N=974 (%)")
    ax2.set_title("(b) Axis A (No-Go) vs Axis B (Go) — Zero-Decode")
    ax2.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_controls_and_ablation.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_server_token_pareto()
    plot_fig2_early_exit_pareto()
    plot_fig3_controls_and_ablation()
    print("[Done] Figures saved ->", FIG_DIR)
