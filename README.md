# MEROS — Multi-state Ensemble Refinement for Occupancy Statistics

A configurable pipeline for multi-state occupancy and B-factor analysis in
macromolecular crystallography. MEROS generates modified PDB files with
randomised occupancy and B-factor values for defined residue groups, refines
them against experimental diffraction data, and analyses how well the
refinement recovers the known (input) values.

---

## Table of Contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [Configuration (YAML)](#configuration-yaml)
6. [Multi-Dataset Mode](#multi-dataset-mode)
7. [Phenix Parameter File](#phenix-parameter-file)
8. [SLURM Cluster Mode](#slurm-cluster-mode)
9. [Output Files](#output-files)
10. [Tips](#tips)

---

## Overview

The pipeline has three steps that can be enabled independently:

| Step       | Description |
|------------|-------------|
| **generate** | Create *N* modified PDB files. For each group of residues, a random occupancy (uniform over a configurable range) and a random isotropic B-factor are assigned. |
| **refine**   | Run reciprocal-space refinement (phenix.refine) on every modified PDB against the experimental MTZ. This can run locally with multiprocessing or as a SLURM array job. |
| **analyze**  | Parse refined PDBs, extract occupancy / B-factor / R-factors, compute statistics, and generate scatter plots, histograms, and summary panels. |

---

## Requirements

- **Python ≥ 3.8** with the following packages:
  - `numpy`
  - `pandas`
  - `matplotlib`
  - `pyyaml`
- **Phenix** (tested with 1.20 and 1.21.1) for the refinement step.

---

## Installation

### 1. Create a conda environment

```bash
module load anaconda3               # if on a cluster
conda create -n meros-env python=3.10 numpy pandas matplotlib pyyaml -y
conda activate meros-env
```

### 2. Clone or copy MEROS

Copy the `MEROS/` directory to a convenient location:

```
MEROS/
├── meros.py               # CLI entry point
├── config.py              # YAML loading & validation
├── generate.py            # PDB generation
├── refine.py              # Refinement orchestration
├── analyze.py             # Result extraction & plotting
├── pdb_utils.py           # Shared PDB file utilities
├── meros_template.yaml    # Annotated configuration template
└── README.md              # This file
```

### 3. Make sure phenix is available

```bash
module load phenix          # cluster-specific; check with your admin
phenix.version              # verify it runs
```

---

## Quick Start

```bash
# 1. Generate a template configuration file
python meros.py --template > my_config.yaml

# 2. Edit my_config.yaml — set paths to your PDB, MTZ, and groups

# 3. Run the pipeline
python meros.py my_config.yaml
```

To run only specific steps, toggle `true` / `false` under the `run:` section:

```yaml
run:
  generate: true
  refine: true
  analyze: true
```

---

## Configuration (YAML)

Run `python meros.py --template` to get a fully annotated template. Key
sections:

### `input`

| Key            | Description |
|----------------|-------------|
| `pdb`          | Path to the starting PDB model. |
| `mtz`          | Path to the experimental reflection data (MTZ). |
| `phenix_params`| *(Optional)* Path to a phenix.refine `.params` file. |

### `output`

| Key               | Description |
|-------------------|-------------|
| `directory`       | Working directory for all output (default: `.`). |
| `prefix`          | File-name prefix for outputs (default: `meros`). |
| `modified_pdbs_dir` | Subdirectory for generated PDBs. |
| `refinement_dir`  | Subdirectory for refinement results. |
| `overwrite`       | Overwrite existing files (default: `false`). |

### `groups`

Define the multi-state residue groups. Each group gets its own random
occupancy and B-factor.

Residue format:

| Syntax | Meaning |
|--------|---------|
| `"A:301"` | Chain A, residue 301 — any/first altloc |
| `"A:301:A"` | Chain A, residue 301, altloc **A** only |
| `"A:301:B"` | Chain A, residue 301, altloc **B** only |

If a residue has alternate conformers and no altloc is specified, MEROS
uses blank-altloc atoms or, if none exist, the first conformer encountered
in the file (typically `A`).

```yaml
groups:
  Michaelis_Menten:
    residues: ["A:301"]        # no altloc → first/blank
    color: "#0072B2"
  Acyl_enzyme:
    residues: ["A:302:B"]      # altloc B only
    color: "#60D4B4"
  Native:
    residues: ["S:162", "S:163", "B:1"]
    color: "#FFB000"
```

**Important:** Use exactly the same group definitions across all datasets so
that legends, CSV columns, and plots remain consistent.

Occupancy values are **not** constrained to sum to 1 across groups. Each
group's occupancy is sampled independently.

### `generation`

| Key               | Default      | Description |
|-------------------|-------------|-------------|
| `n_replicates`    | 500         | Number of modified PDBs to generate. |
| `occupancy_range` | [0.01, 0.99] | Uniform random occupancy range. |
| `bfactor_range`   | [10, 50]    | Integer B-factor range. |

### `refinement`

| Key          | Default  | Description |
|------------- |----------|-------------|
| `engine`     | `phenix` | Refinement engine. |
| `nice_level` | 10       | Run with `nice -n VALUE` (0 = normal priority). |
| `save_logs`  | `true`   | Save `stdout.log` and `stderr.log` per directory. |

### `compute`

| Key                  | Default  | Description |
|----------------------|----------|-------------|
| `mode`               | `local`  | `local` or `slurm`. |
| `n_parallel`         | 20       | Max concurrent local refinement jobs. |
| `slurm.*`            | —        | SLURM-specific settings (see template). |

### `plots`

| Key                          | Default | Description |
|------------------------------|---------|-------------|
| `dpi`                        | 300     | Figure resolution. |
| `format`                     | `png`   | Output format: `png`, `pdf`, `svg`. |
| `individual_group_histograms`| `true`  | Create per-group histogram files. |
| `scatter.occupancy_range`    | [-0.03, 1.03] | X-axis limits. |
| `scatter.bfactor_range`      | [15, 125]     | Y-axis limits. |
| `histograms.occupancy_bins`  | 100     | Histogram bin count. |
| `histograms.bfactor_bins`    | 100     | Histogram bin count. |

---

## Multi-Dataset Mode

To process multiple structures in a single run, add a `datasets` section to
the YAML file. When present, the `input` section is ignored and MEROS loops
over each dataset:

```yaml
datasets:
  - directory: "/data/Soak_CTXM14_E166A_PIP3_3h"
    pdb: "model.pdb"
    mtz: "data.mtz"
    phenix_params: "refinement.params"   # optional per-dataset

  - directory: "/data/Soak_CTXM14_S70A_PIP3_6h"
    pdb: "model.pdb"
    mtz: "data.mtz"

  - directory: "/data/Soak_CTXM14_S70G_PIP3_3h"
    pdb: "model.pdb"
    mtz: "data.mtz"
```

Each dataset's `directory` is used as the output directory. All pipeline
steps (generate → refine → analyze) run in sequence for each
dataset before moving to the next.

---

## Phenix Parameter File

A `.params` file lets you control refinement strategy, target weights,
restraints, and more. To create one from a previous refinement:

```bash
phenix.refine --diff_params previous_refinement.def > my_refinement.params
```

Then edit the file:
- **Remove** any `input` and `output` lines (MEROS sets those automatically).
- **Check** that ligand restraint (`.cif`) file paths are correct and
  accessible from the working directory.

### Phenix version note

Parameter syntax changed in **phenix ≥ 1.21.1**:

```
# Old syntax (≤ 1.20):
refinement.input.xray_data.r_free_flags.generate = True

# New syntax (≥ 1.21.1):
data_manager.r_free_flags.generate = True
```

Check your phenix version with `phenix.version` and adjust accordingly.

---

## SLURM Cluster Mode

Set `compute.mode: "slurm"` in the YAML. MEROS will generate a batch
script, submit an array job, and automatically poll until all tasks
complete before proceeding to analysis. Configure the SLURM parameters:

```yaml
compute:
  mode: "slurm"
  slurm:
    partition: "batch"
    cpus_per_task: 4
    memory: "8G"
    time: "02:00:00"
    array_batch_size: 20
    modules: ["phenix/1.21.1"]
    conda_env: "meros-env"
```

SLURM mode works with both single-dataset and multi-dataset configurations.
In multi-dataset mode, MEROS processes each dataset sequentially: it
generates PDBs, submits and waits for the SLURM refinement array, runs
analysis, then moves on to the next dataset. This makes it easy to queue
a large batch of datasets to run unattended (e.g. over a weekend).

Each array task calls `meros.py <config> --refine-single N` to refine a
single PDB. MEROS writes a self-contained per-dataset config into each
working directory so that array tasks always find the correct paths.

---

## Output Files

After a complete run, you will find the following files. The two-digit step
number (`01_`, `03_`) groups related files together in any file
browser:

```
<output.directory>/
├── <modified_pdbs_dir>/
│   ├── modified_001.pdb                     # Modified PDBs
│   ├── modified_002.pdb
│   └── ...
├── <refinement_dir>/
│   ├── modified_001/
│   │   ├── modified_001_refined_001.pdb
│   │   ├── stdout.log
│   │   └── stderr.log
│   ├── modified_002/
│   └── ...
│
│  # Step 1 — generate
├── <prefix>_01_input_log.csv                # Input occupancy / B-factor log
├── <prefix>_01_input_scatter.png            # Input scatter (all groups)
├── <prefix>_01_input_scatter_groups.png     # Input scatter (coloured by group)
│
│  # Step 3 — analyze
├── <prefix>_03_rfactors.csv                 # R-work / R-free per refinement
├── <prefix>_03_r_factor_histogram.png       # R-factor distribution
├── <prefix>_03_bfactors_overall.csv         # Overall B-factor per refinement
├── <prefix>_03_occ_bfac_values.csv          # Occupancy & B-factor per group
├── <prefix>_03_occ_bfac_summary.csv         # Summary statistics
├── <prefix>_03_occ_histograms.png           # Occupancy histograms (all groups)
├── <prefix>_03_occ_hist_<Group>.png         # Per-group occupancy histogram
├── <prefix>_03_bfac_histograms.png          # B-factor histograms (all groups)
├── <prefix>_03_bfac_hist_<Group>.png        # Per-group B-factor histogram
├── <prefix>_03_scatter_all.png              # Input vs. refined scatter
├── <prefix>_03_scatter_means.png            # Refined with mean ± SD overlay
├── <prefix>_03_scatter_means_only.png       # Means ± SD only
├── <prefix>_03_summary_panel.png            # 4-panel overview
```

### Plot descriptions

| Plot | Content |
|------|---------|
| **03_scatter_all** | Input vs. refined occupancy and B-factor per group. |
| **03_scatter_means** | Same as above with group means ± std overlaid. |
| **03_scatter_means_only** | Only group means ± std (no individual points). |
| **03_occ_histograms** | Overlaid occupancy histograms for all groups, with mean lines. |
| **03_bfac_histograms** | Horizontal B-factor histograms for all groups, with mean lines. |
| **03_r_factor_histogram** | Distribution of R-work and R-free across all refinements. |
| **03_summary_panel** | 4-panel overview: B-factor histograms, scatter, means, and occupancy histograms. |
| **03_occ/bfac_hist_\<Group\>** | Separate occupancy / B-factor histogram per group (if enabled). |

---

## Tips

### Long-running jobs

For large runs (many replicates), use a terminal multiplexer so the job
survives disconnection:

```bash
# GNU Screen
screen -S meros
python meros.py my_config.yaml
# Detach: Ctrl-a d
# Reattach: screen -r meros

# tmux
tmux new -s meros
python meros.py my_config.yaml
# Detach: Ctrl-b d
# Reattach: tmux attach -t meros
```

### Recommended replicate counts

Start with a small number (e.g. 10–50) to verify everything works, then
scale up. In testing, 500 replicates gave stable statistics.

### Checking results quickly

Disable `generate` and `refine` to re-run only the analysis on existing
refinement output:

```yaml
run:
  generate: false
  refine: false
  analyze: true
  angles: false
```

### Process priority

By default, refinement runs with `nice -n 10` to avoid monopolising shared
machines. Set `refinement.nice_level: 0` for full priority.
