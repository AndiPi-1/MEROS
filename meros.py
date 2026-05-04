#!/usr/bin/env python3
"""
MEROS — Multi-state Ensemble Refinement for Occupancy Statistics

A configurable pipeline for multi-state occupancy and B-factor refinement
analysis in macromolecular crystallography.

Usage
-----
    python meros.py <config.yaml>                      Run configured steps
    python meros.py --template                         Print template config
    python meros.py <config.yaml> --refine-single N    Refine PDB #N (SLURM)
"""

import argparse
import copy
import os
import sys

# Ensure MEROS package directory is on the import path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
import generate
import refine
import analyze


def main():
    parser = argparse.ArgumentParser(
        prog="meros",
        description="MEROS — Multi-state Ensemble Refinement "
                    "for Occupancy Statistics",
    )
    parser.add_argument(
        "config", nargs="?",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--template", action="store_true",
        help="Print a template configuration file to stdout and exit",
    )
    parser.add_argument(
        "--refine-single", type=int, metavar="N",
        help="Refine only PDB #N (used internally by SLURM array jobs)",
    )
    args = parser.parse_args()

    # ── template mode ─────────────────────────────────────────────────────
    if args.template:
        config.print_template()
        return

    if not args.config:
        parser.print_help()
        sys.exit(1)

    cfg = config.load(args.config)

    # ── SLURM single-refinement mode ──────────────────────────────────────
    if args.refine_single is not None:
        refine.run_single(cfg, args.refine_single)
        return

    # ── banner ────────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  MEROS — Multi-state Ensemble Refinement")
    print("         for Occupancy Statistics")
    print("=" * 60)

    datasets = cfg.get("datasets")
    if datasets:
        print(f"\n  Multi-dataset mode: {len(datasets)} dataset(s)\n")
        for i, ds in enumerate(datasets, 1):
            ds_cfg = _make_dataset_config(cfg, ds)
            label = os.path.basename(ds["directory"])
            print()
            print("=" * 60)
            print(f"  Dataset {i}/{len(datasets)}: {label}")
            print("=" * 60)
            _run_pipeline(ds_cfg, args.config)
    else:
        _run_pipeline(cfg, args.config)

    print()
    print("=" * 60)
    print("  MEROS complete")
    print("=" * 60)
    print()


def _make_dataset_config(base_cfg, ds):
    """Create a per-dataset config by overriding input/output fields."""
    cfg = copy.deepcopy(base_cfg)
    cfg.pop("datasets", None)  # single-dataset config; drop multi-dataset list
    if ds.get("pdb"):
        cfg["input"]["pdb"] = ds["pdb"]
    if ds.get("mtz"):
        cfg["input"]["mtz"] = ds["mtz"]
    if ds.get("phenix_params"):
        cfg["input"]["phenix_params"] = ds["phenix_params"]
    cfg["output"]["directory"] = ds["directory"]
    if ds.get("title"):
        cfg["plots"]["title"] = ds["title"]
    return cfg


def _run_pipeline(cfg, config_path):
    """Execute the enabled pipeline steps."""
    run_cfg = cfg.get("run", {})

    # Step 1 — generate
    if run_cfg.get("generate"):
        print("\n▸ Step 1: Generate modified PDBs")
        print("-" * 40)
        generate.run(cfg)

    # Step 2 — refine
    if run_cfg.get("refine"):
        print("\n▸ Step 2: Refinement")
        print("-" * 40)
        refine.run(cfg, config_path)

    # Step 3 — analyze
    if run_cfg.get("analyze"):
        print("\n▸ Step 3: Analyze results")
        print("-" * 40)
        analyze.run(cfg)



if __name__ == "__main__":
    main()
