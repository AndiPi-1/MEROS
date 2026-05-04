"""MEROS — Generate modified PDB files with random occupancy and B-factor values."""

import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import pdb_utils


def run(config):
    """Generate modified PDB replicates with randomised occupancy / B-factor."""
    inp = config["input"]
    out = config["output"]
    gen = config["generation"]
    groups = config["groups"]

    pdb_path = inp["pdb"] if os.path.isabs(inp["pdb"]) else os.path.join(out["directory"], inp["pdb"])
    if not os.path.isfile(pdb_path):
        raise FileNotFoundError(f"Input PDB not found: {pdb_path}")

    output_dir = os.path.join(out["directory"], out["modified_pdbs_dir"])
    os.makedirs(output_dir, exist_ok=True)

    n = gen["n_replicates"]
    occ_min, occ_max = gen["occupancy_range"]
    bfac_min, bfac_max = int(gen["bfactor_range"][0]), int(gen["bfactor_range"][1])
    prefix = out["prefix"]
    width = max(3, len(str(n)))

    # Guard: check that enough unique (occ, bfac) combinations exist per group
    n_occ_values = int(round((occ_max - occ_min) * 100)) + 1
    n_bfac_values = bfac_max - bfac_min + 1
    max_combos = n_occ_values * n_bfac_values
    if n > max_combos:
        raise ValueError(
            f"n_replicates ({n}) exceeds the number of unique "
            f"(occupancy, b_factor) combinations ({max_combos}) possible "
            f"with occupancy_range={list(gen['occupancy_range'])} "
            f"(2 decimal places) and bfactor_range=[{bfac_min}, {bfac_max}] "
            f"(integers). Widen the ranges or reduce n_replicates."
        )

    with open(pdb_path) as f:
        pdb_content = f.read()

    log_rows = []
    used_combos = set()

    print(f"Generating {n} modified PDB files ...")
    for i in range(1, n + 1):
        modifications = []
        for group_name, group_info in groups.items():
            targets = pdb_utils.parse_group_targets(group_info)
            while True:
                occ = round(random.uniform(occ_min, occ_max), 2)
                bfac = random.randint(bfac_min, bfac_max)
                key = (group_name, occ, bfac)
                if key not in used_combos:
                    used_combos.add(key)
                    break
            modifications.append((group_name, targets, occ, bfac))
            log_rows.append({
                "file": f"modified_{i:0{width}}.pdb",
                "group": group_name,
                "occupancy": occ,
                "b_factor": bfac,
            })

        content = pdb_content
        for _, targets, occ, bfac in modifications:
            content = _modify_pdb(content, targets, occ, bfac)

        out_path = os.path.join(output_dir, f"modified_{i:0{width}}.pdb")
        with open(out_path, "w") as f:
            f.write(content)

        if i % 50 == 0 or i == n:
            print(f"  {i}/{n}")

    log_df = pd.DataFrame(log_rows)
    log_path = os.path.join(out["directory"], f"{prefix}_01_input_log.csv")
    log_df.to_csv(log_path, index=False)

    _plot_input(config, log_df)

    print(f"✅ {n} modified PDBs saved in '{output_dir}'")
    print(f"📄 Log: {log_path}")


# ── helpers ───────────────────────────────────────────────────────────────

def _modify_pdb(content, targets, occ, bfac):
    """Replace occupancy and B-factor for atoms belonging to target residues.

    Args:
        content: PDB file content as string.
        targets: set of (chain, resnum, altloc_or_None) tuples.
        occ: New occupancy value.
        bfac: New B-factor value.
    """
    lines = content.splitlines()
    new_lines = []
    seen_first = set()
    for line in lines:
        if line.startswith("ATOM") or line.startswith("HETATM"):
            chain = line[21].strip()
            res_num = line[22:26].strip()
            alt_loc = line[16].strip()
            matched = False
            for t_chain, t_resnum, t_altloc in targets:
                if chain != t_chain or res_num != t_resnum:
                    continue
                if t_altloc is not None:
                    if alt_loc != t_altloc:
                        continue
                else:
                    key = (chain, res_num, line[12:16].strip())
                    if alt_loc == "":
                        pass
                    elif key not in seen_first:
                        seen_first.add(key)
                    else:
                        continue
                matched = True
                break
            if matched:
                line = line[:54] + f"{occ:6.2f}{bfac:6.2f}" + line[66:]
        new_lines.append(line)
    return "\n".join(new_lines)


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


def _plot_input(config, log_df):
    """Create scatter plots of the input (randomised) occupancy vs B-factor."""
    out = config["output"]
    groups = config["groups"]
    prefix = out["prefix"]
    dpi = config["plots"]["dpi"]
    fmt = config["plots"]["format"]
    work = out["directory"]

    # Plot title label
    title = config.get("plots", {}).get("title")
    if not title:
        title = os.path.basename(os.path.abspath(work))

    # All points, one colour
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(log_df["occupancy"], log_df["b_factor"],
               color="dodgerblue", alpha=0.7, edgecolors="k", linewidths=0.3)
    ax.set_title(f"{title}: Input Occupancy vs. B-Factor (all groups)")
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    fig.savefig(os.path.join(work, f"{prefix}_01_input_scatter.{fmt}"), dpi=dpi)
    plt.close(fig)

    # By group
    fig, ax = plt.subplots(figsize=(8, 6))
    for group_name, group_info in groups.items():
        gdf = log_df[log_df["group"] == group_name]
        ax.scatter(gdf["occupancy"], gdf["b_factor"],
                   color=group_info["color"], alpha=0.8, edgecolors="k",
                   linewidths=0.3, label=group_name)
    ax.set_title(f"{title}: Input Occupancy vs. B-Factor")
    ax.set_xlabel("Occupancy")
    ax.set_ylabel("B-Factor")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _style_ax(ax, config)
    fig.savefig(os.path.join(work, f"{prefix}_01_input_scatter_groups.{fmt}"), dpi=dpi)
    plt.close(fig)
