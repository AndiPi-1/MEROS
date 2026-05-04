"""MEROS — Result extraction, statistics, and plotting."""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pdb_utils


def run(config):
    """Extract results from refined PDBs, compute statistics, and create plots."""
    out = config["output"]
    groups = config["groups"]
    prefix = out["prefix"]
    work_dir = out["directory"]

    # Plot title label: use explicit config value, or fall back to directory name
    dir_label = _plot_label(config)

    # ── 1. Find refined PDBs ──────────────────────────────────────────────
    refine_dir = os.path.join(work_dir, out["refinement_dir"])
    pattern = os.path.join(refine_dir, "*", "*_refined_001.pdb")
    pdb_files = sorted(glob.glob(pattern))

    if not pdb_files:
        print(f"❌ No refined PDB files found in '{refine_dir}'")
        return

    print(f"Found {len(pdb_files)} refined PDB files")

    # ── 2. R-factors ──────────────────────────────────────────────────────
    print("Extracting R-factors ...")
    r_rows = []
    for pdb_path in pdb_files:
        rw, rf = pdb_utils.extract_r_factors(pdb_path)
        r_rows.append({
            "file": os.path.basename(os.path.dirname(pdb_path)),
            "r_work": rw,
            "r_free": rf,
        })
    r_df = pd.DataFrame(r_rows)
    r_path = os.path.join(work_dir, f"{prefix}_03_rfactors.csv")
    r_df.to_csv(r_path, index=False)
    print(f"  → {r_path}")

    # ── 3. Overall B-factors from REMARK lines ────────────────────────────
    print("Extracting overall B-factors ...")
    overall_b_rows = []
    for pdb_path in pdb_files:
        b_overall = pdb_utils.extract_overall_b_factor(pdb_path)
        overall_b_rows.append({
            "file": os.path.basename(os.path.dirname(pdb_path)),
            "overall_b": b_overall,
        })
    ob_df = pd.DataFrame(overall_b_rows)
    ob_path = os.path.join(work_dir, f"{prefix}_03_bfactors_overall.csv")
    ob_df.to_csv(ob_path, index=False)
    print(f"  → {ob_path}")

    # ── 4. Group occupancy / B-factor ─────────────────────────────────────
    print("Extracting group occupancy / B-factor values ...")
    gv_rows = []
    for pdb_path in pdb_files:
        file_label = os.path.basename(os.path.dirname(pdb_path))
        vals = pdb_utils.extract_group_values(pdb_path, groups)
        for v in vals:
            v["file"] = file_label
            gv_rows.append(v)
    gv_df = pd.DataFrame(gv_rows)
    gv_path = os.path.join(work_dir, f"{prefix}_03_occ_bfac_values.csv")
    gv_df.to_csv(gv_path, index=False)
    print(f"  → {gv_path}")

    # ── 5. Summary statistics ─────────────────────────────────────────────
    print("Computing summary statistics ...")
    summary_rows = []
    for group_name in groups:
        g = gv_df[gv_df["group_name"] == group_name]
        if g.empty:
            continue
        for col, label, unit in [("occupancy", "Occupancy", ""),
                                  ("b_factor", "B-factor", "Å²")]:
            vals = g[col].dropna().values
            if len(vals) == 0:
                continue
            summary_rows.append({
                "group": group_name,
                "parameter": label,
                "unit": unit,
                "n": len(vals),
                "mean": round(np.mean(vals), 4),
                "std": round(np.std(vals, ddof=1), 4),
                "sem": round(np.std(vals, ddof=1) / np.sqrt(len(vals)), 4),
                "min": round(np.min(vals), 4),
                "max": round(np.max(vals), 4),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(work_dir, f"{prefix}_03_occ_bfac_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  → {summary_path}")

    # Print summary table
    print()
    print("Summary Statistics:")
    print("-" * 60)
    for _, row in summary_df.iterrows():
        print(f"  {row['group']:20s}  {row['parameter']:12s}  "
              f"{row['mean']:.4f} ± {row['sem']:.4f} (SEM),  "
              f"SD = {row['std']:.4f},  n = {row['n']}")

    # ── 6. Plots ──────────────────────────────────────────────────────────
    print()
    print("Creating plots ...")
    _plot_scatter_comparison(config, gv_df, dir_label)
    _plot_scatter_means(config, gv_df, dir_label)
    _plot_scatter_means_only(config, gv_df, dir_label)
    _plot_occ_histograms(config, gv_df, dir_label)
    _plot_bfac_histograms(config, gv_df, dir_label)
    if config["plots"].get("individual_group_histograms", True):
        _plot_individual_histograms(config, gv_df, dir_label)
    _plot_r_factor_histogram(config, r_df, dir_label)
    _plot_summary_panel(config, gv_df, r_df, dir_label)

    print("✅ Analysis complete")


# ── helpers ───────────────────────────────────────────────────────────────

def _out_path(config, suffix):
    return os.path.join(
        config["output"]["directory"],
        f"{config['output']['prefix']}_03_{suffix}.{config['plots']['format']}",
    )


def _plot_label(config):
    """Return the label used in plot titles.

    Uses ``plots.title`` from the config if set, otherwise falls back
    to the basename of the output directory.
    """
    title = config.get("plots", {}).get("title")
    if title:
        return title
    return os.path.basename(os.path.abspath(config["output"]["directory"]))


def _style_ax(ax, config):
    """Apply publication-style formatting: thick frame, bold axes, optional legend removal."""
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")
    for tick in ax.xaxis.get_major_ticks():
        tick.label1.set_fontweight("bold")
    for tick in ax.yaxis.get_major_ticks():
        tick.label1.set_fontweight("bold")
    ax.tick_params(width=1.5, length=5)
    if not config["plots"].get("show_legend", True):
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()


# ── plots ─────────────────────────────────────────────────────────────────

def _plot_scatter_comparison(config, gv_df, dir_label):
    """Input (light-gray) vs refined (coloured) scatter."""
    out = config["output"]
    groups = config["groups"]
    prefix = out["prefix"]
    scatter_cfg = config["plots"]["scatter"]

    fig, ax = plt.subplots(figsize=(8, 6))

    # Input data if available
    log_path = os.path.join(out["directory"], f"{prefix}_01_input_log.csv")
    if os.path.isfile(log_path):
        input_df = pd.read_csv(log_path)
        ax.scatter(input_df["occupancy"], input_df["b_factor"],
                   color="lightgray", alpha=0.5, edgecolors="none",
                   s=20, label="Input", zorder=1)

    for group_name, group_info in groups.items():
        g = gv_df[gv_df["group_name"] == group_name]
        ax.scatter(g["occupancy"], g["b_factor"],
                   color=group_info["color"], alpha=0.8, edgecolors="k",
                   linewidths=0.3, s=30, label=f"{group_name} (refined)",
                   zorder=2)

    if scatter_cfg["occupancy_range"] != "auto":
        ax.set_xlim(scatter_cfg["occupancy_range"])
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.set_title(f"{dir_label}: Input vs. Refined Occupancy and B-Factor")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    path = _out_path(config, "scatter_all")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")


def _plot_scatter_means(config, gv_df, dir_label):
    """Refined values with mean ± SD overlay."""
    groups = config["groups"]
    scatter_cfg = config["plots"]["scatter"]

    fig, ax = plt.subplots(figsize=(8, 6))

    stats = {}
    for group_name, group_info in groups.items():
        g = gv_df[gv_df["group_name"] == group_name]
        if g.empty:
            continue
        occs, bfacs = g["occupancy"].values, g["b_factor"].values
        stats[group_name] = {
            "mo": np.mean(occs), "so": np.std(occs, ddof=1),
            "mb": np.mean(bfacs), "sb": np.std(bfacs, ddof=1),
        }
        ax.scatter(occs, bfacs, color=group_info["color"], alpha=0.6, s=30,
                   edgecolors="k", linewidths=0.3, label=group_name)

    for group_name, group_info in groups.items():
        if group_name not in stats:
            continue
        s = stats[group_name]
        ax.errorbar(s["mo"], s["mb"], xerr=s["so"], yerr=s["sb"],
                    color=group_info["color"], marker="o", markersize=12,
                    markeredgecolor="black", markeredgewidth=2,
                    elinewidth=2, capsize=5, capthick=2, ecolor="black",
                    zorder=10)

    # Stats text box
    lines = []
    for gn in groups:
        if gn in stats:
            s = stats[gn]
            lines.append(f"{gn}: Occ={s['mo']:.3f}±{s['so']:.3f}, "
                         f"B={s['mb']:.1f}±{s['sb']:.1f}")
    if lines:
        ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
                va="top", fontsize=8,
                bbox=dict(boxstyle="round", fc="white", alpha=0.9))

    if scatter_cfg["occupancy_range"] != "auto":
        ax.set_xlim(scatter_cfg["occupancy_range"])
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.set_title(f"{dir_label}: Refined Occ. vs. B-Factor (with mean ± SD)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    path = _out_path(config, "scatter_means")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")


def _plot_scatter_means_only(config, gv_df, dir_label):
    """Only group means with error bars (no individual points)."""
    groups = config["groups"]
    scatter_cfg = config["plots"]["scatter"]

    fig, ax = plt.subplots(figsize=(8, 6))

    for group_name, group_info in groups.items():
        g = gv_df[gv_df["group_name"] == group_name]
        if g.empty:
            continue
        mo = g["occupancy"].mean()
        so = g["occupancy"].std(ddof=1)
        mb = g["b_factor"].mean()
        sb = g["b_factor"].std(ddof=1)
        ax.errorbar(mo, mb, xerr=so, yerr=sb,
                    color=group_info["color"], marker="o", markersize=14,
                    markeredgecolor="black", markeredgewidth=2,
                    elinewidth=2.5, capsize=6, capthick=2.5, ecolor="black",
                    label=f"{group_name} ({mo:.3f} ± {so:.3f})")

    if scatter_cfg["occupancy_range"] != "auto":
        ax.set_xlim(scatter_cfg["occupancy_range"])
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.set_title(f"{dir_label}: Refined Occ. vs. B-Factor — Means")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    path = _out_path(config, "scatter_means_only")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")


def _plot_occ_histograms(config, gv_df, dir_label):
    """Combined occupancy histogram for all groups."""
    groups = config["groups"]
    n_bins = config["plots"]["histograms"]["occupancy_bins"]

    fig, ax = plt.subplots(figsize=(8, 5))
    for group_name, group_info in groups.items():
        vals = gv_df.loc[gv_df["group_name"] == group_name, "occupancy"].dropna()
        if vals.empty:
            continue
        mean_v = vals.mean()
        ax.hist(vals, bins=n_bins, range=(0, 1), alpha=0.6,
                color=group_info["color"], edgecolor="black", linewidth=0.3,
                label=f"{group_name}: {mean_v:.3f}±{vals.std(ddof=1):.3f}")
        ax.axvline(mean_v, color=group_info["color"], ls="--", lw=2, alpha=0.8)

    ax.set_xlabel("Occupancy")
    ax.set_ylabel("Count")
    ax.set_title(f"{dir_label}: Occupancy Distribution")
    ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    path = _out_path(config, "occ_histograms")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")


def _plot_bfac_histograms(config, gv_df, dir_label):
    """Combined B-factor histogram (horizontal orientation)."""
    groups = config["groups"]
    n_bins = config["plots"]["histograms"]["bfactor_bins"]
    scatter_cfg = config["plots"]["scatter"]

    fig, ax = plt.subplots(figsize=(8, 6))
    all_b = gv_df["b_factor"].dropna()
    if all_b.empty:
        plt.close(fig)
        return
    bmin, bmax = all_b.min() - 5, all_b.max() + 5
    b_bins = np.linspace(bmin, bmax, n_bins + 1)

    for group_name, group_info in groups.items():
        vals = gv_df.loc[gv_df["group_name"] == group_name, "b_factor"].dropna()
        if vals.empty:
            continue
        mean_v = vals.mean()
        ax.hist(vals, bins=b_bins, alpha=0.6, orientation="horizontal",
                color=group_info["color"], edgecolor="black", linewidth=0.3,
                label=f"{group_name}: {mean_v:.1f}±{vals.std(ddof=1):.1f}")
        ax.axhline(mean_v, color=group_info["color"], ls="--", lw=2, alpha=0.8)

    ax.set_ylabel("B-Factor")
    ax.set_xlabel("Count")
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.set_title(f"{dir_label}: B-Factor Distribution")
    ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    path = _out_path(config, "bfac_histograms")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")


def _plot_individual_histograms(config, gv_df, dir_label):
    """Per-group occupancy and B-factor histograms (individual files)."""
    out = config["output"]
    groups = config["groups"]
    prefix = out["prefix"]
    dpi = config["plots"]["dpi"]
    fmt = config["plots"]["format"]
    work = out["directory"]
    n_occ_bins = config["plots"]["histograms"]["occupancy_bins"]
    n_bfac_bins = config["plots"]["histograms"]["bfactor_bins"]

    for group_name, group_info in groups.items():
        color = group_info["color"]

        # Occupancy histogram
        vals = gv_df.loc[gv_df["group_name"] == group_name, "occupancy"].dropna()
        if not vals.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            mean_v = vals.mean()
            ax.hist(vals, bins=n_occ_bins, range=(0, 1), color=color, alpha=0.7,
                    edgecolor="black", linewidth=0.5)
            ax.axvline(mean_v, color="red", ls="--", lw=2,
                       label=f"{group_name}: {mean_v:.3f}±{vals.std(ddof=1):.3f}")
            ax.set_xlabel("Occupancy")
            ax.set_ylabel("Count")
            ax.set_xlim(-0.03, 1.03)
            ax.set_title(f"{dir_label}: {group_name} — Occupancy")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            _style_ax(ax, config)
            path = os.path.join(work, f"{prefix}_03_occ_hist_{group_name}.{fmt}")
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
            print(f"  • {os.path.basename(path)}")

        # B-factor histogram (horizontal)
        vals = gv_df.loc[gv_df["group_name"] == group_name, "b_factor"].dropna()
        if not vals.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            mean_v = vals.mean()
            b_bins = np.linspace(vals.min() - 5, vals.max() + 5, n_bfac_bins + 1)
            ax.hist(vals, bins=b_bins, color=color, alpha=0.7,
                    edgecolor="black", linewidth=0.5, orientation="horizontal")
            ax.axhline(mean_v, color="red", ls="--", lw=2,
                       label=f"{group_name}: {mean_v:.1f}±{vals.std(ddof=1):.1f}")
            ax.set_ylabel("B-Factor")
            ax.set_xlabel("Count")
            ax.set_title(f"{dir_label}: {group_name} — B-Factor")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            _style_ax(ax, config)
            path = os.path.join(work, f"{prefix}_03_bfac_hist_{group_name}.{fmt}")
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
            print(f"  • {os.path.basename(path)}")


def _plot_r_factor_histogram(config, r_df, dir_label):
    """Histogram of R-work and R-free values."""
    fig, ax = plt.subplots(figsize=(8, 5))
    rw = r_df["r_work"].dropna()
    rf = r_df["r_free"].dropna()

    if rw.empty and rf.empty:
        plt.close(fig)
        return

    lo = min(rw.min() if not rw.empty else 1, rf.min() if not rf.empty else 1)
    hi = max(rw.max() if not rw.empty else 0, rf.max() if not rf.empty else 0)
    bins = np.linspace(lo - 0.005, hi + 0.005, 40)

    if not rw.empty:
        ax.hist(rw, bins=bins, alpha=0.6, color="skyblue", edgecolor="k",
                linewidth=0.3, label=f"R-work (μ={rw.mean():.4f})")
    if not rf.empty:
        ax.hist(rf, bins=bins, alpha=0.6, color="salmon", edgecolor="k",
                linewidth=0.3, label=f"R-free (μ={rf.mean():.4f})")

    ax.set_xlabel("R-factor")
    ax.set_ylabel("Count")
    ax.set_title(f"{dir_label}: R-factor Distribution")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    path = _out_path(config, "r_factor_histogram")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")


def _plot_summary_panel(config, gv_df, r_df, dir_label):
    """4-panel summary figure combining the key plots."""
    groups = config["groups"]
    scatter_cfg = config["plots"]["scatter"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"MEROS — {dir_label}", fontsize=15, fontweight="bold")

    # ── Panel 1 (upper-left): B-factor histogram (horizontal) ────────────
    ax = axes[0, 0]
    all_b = gv_df["b_factor"].dropna()
    if not all_b.empty:
        n_bins = config["plots"]["histograms"]["bfactor_bins"]
        bmin, bmax = all_b.min() - 5, all_b.max() + 5
        b_bins = np.linspace(bmin, bmax, n_bins + 1)
        for gn, gi in groups.items():
            vals = gv_df.loc[gv_df["group_name"] == gn, "b_factor"].dropna()
            if not vals.empty:
                ax.hist(vals, bins=b_bins, alpha=0.6, orientation="horizontal",
                        color=gi["color"], edgecolor="k", linewidth=0.2,
                        label=f"{gn}: {vals.mean():.1f}±{vals.std(ddof=1):.1f}")
                ax.axhline(vals.mean(), color=gi["color"], ls="--", lw=2, alpha=0.8)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title("B-Factor Distribution", fontsize=12, fontweight="bold")
    ax.set_ylabel("B-Factor")
    ax.set_xlabel("Count")
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.grid(True, alpha=0.3)

    # ── Panel 2 (upper-right): scatter with points ────────────────────────
    ax = axes[0, 1]
    for gn, gi in groups.items():
        g = gv_df[gv_df["group_name"] == gn]
        if not g.empty:
            ax.scatter(g["occupancy"], g["b_factor"], color=gi["color"],
                       alpha=0.8, edgecolors="k", s=20, label=gn)
    if scatter_cfg["occupancy_range"] != "auto":
        ax.set_xlim(scatter_cfg["occupancy_range"])
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.set_title("Refined Occ. vs. B-Factor", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 3 (lower-left): means only ──────────────────────────────────
    ax = axes[1, 0]
    for gn, gi in groups.items():
        g = gv_df[gv_df["group_name"] == gn]
        if g.empty:
            continue
        mo, so = g["occupancy"].mean(), g["occupancy"].std(ddof=1)
        mb, sb = g["b_factor"].mean(), g["b_factor"].std(ddof=1)
        ax.errorbar(mo, mb, xerr=so, yerr=sb, color=gi["color"],
                    marker="o", markersize=12, markeredgecolor="k",
                    markeredgewidth=2, elinewidth=2, capsize=5, capthick=2,
                    ecolor="k", label=gn)
    if scatter_cfg["occupancy_range"] != "auto":
        ax.set_xlim(scatter_cfg["occupancy_range"])
    if scatter_cfg["bfactor_range"] != "auto":
        ax.set_ylim(scatter_cfg["bfactor_range"])
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.set_title("Means ± SD", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Panel 4 (lower-right): occupancy histograms ──────────────────────
    ax = axes[1, 1]
    n_bins = config["plots"]["histograms"]["occupancy_bins"]
    for gn, gi in groups.items():
        vals = gv_df.loc[gv_df["group_name"] == gn, "occupancy"].dropna()
        if not vals.empty:
            ax.hist(vals, bins=n_bins, range=(0, 1), alpha=0.6,
                    color=gi["color"], edgecolor="k", linewidth=0.2,
                    label=f"{gn}: {vals.mean():.3f}±{vals.std(ddof=1):.3f}")
            ax.axvline(vals.mean(), color=gi["color"], ls="--", lw=2, alpha=0.8)
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("Count")
    ax.set_title("Occupancy Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for _ax in axes.flat:
        _style_ax(_ax, config)
    path = _out_path(config, "summary_panel")
    fig.savefig(path, dpi=config["plots"]["dpi"])
    plt.close(fig)
    print(f"  • {os.path.basename(path)}")
