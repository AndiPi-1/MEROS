"""MEROS — Configuration loader and validator."""

import os
import sys

try:
    import yaml
except ImportError:
    print("❌ PyYAML is required.  Install with:  pip install pyyaml")
    sys.exit(1)

TEMPLATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "meros_template.yaml")


def load(path):
    """Load and validate a MEROS YAML configuration file."""
    if not os.path.isfile(path):
        print(f"❌ Configuration file not found: {path}")
        sys.exit(1)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    _validate(cfg, path)
    _set_defaults(cfg)
    return cfg


def print_template():
    """Print the template configuration to stdout."""
    with open(TEMPLATE_PATH) as f:
        print(f.read())


# ── internal helpers ──────────────────────────────────────────────────────

def _validate(cfg, path):
    """Check for required fields and flag problems early."""
    errors = []
    if "run" not in cfg:
        errors.append("Missing 'run' section")
    if "groups" not in cfg or not cfg["groups"]:
        errors.append("Missing or empty 'groups' section")

    run = cfg.get("run", {})
    inp = cfg.get("input", {})
    datasets = cfg.get("datasets")

    # In multi-dataset mode the per-dataset entries provide pdb/mtz
    if not datasets:
        if run.get("generate") or run.get("refine"):
            if not inp.get("pdb"):
                errors.append("input.pdb is required when generate or refine "
                              "is enabled (or use the 'datasets' section)")
        if run.get("refine"):
            if not inp.get("mtz"):
                errors.append("input.mtz is required when refine is enabled "
                              "(or use the 'datasets' section)")
    else:
        for i, ds in enumerate(datasets):
            if not ds.get("directory"):
                errors.append(f"datasets[{i}].directory is required")
            if (run.get("generate") or run.get("refine")) and not ds.get("pdb"):
                errors.append(f"datasets[{i}].pdb is required")
            if run.get("refine") and not ds.get("mtz"):
                errors.append(f"datasets[{i}].mtz is required")

    # Validate generation ranges
    gen = cfg.get("generation", {})
    occ_range = gen.get("occupancy_range")
    if occ_range and len(occ_range) == 2 and occ_range[0] >= occ_range[1]:
        errors.append("generation.occupancy_range: min must be less than max")
    bfac_range = gen.get("bfactor_range")
    if bfac_range and len(bfac_range) == 2 and bfac_range[0] >= bfac_range[1]:
        errors.append("generation.bfactor_range: min must be less than max")

    if errors:
        print(f"❌ Configuration errors in {path}:")
        for e in errors:
            print(f"   • {e}")
        sys.exit(1)


def _set_defaults(cfg):
    """Fill in default values for every optional field."""
    cfg.setdefault("input", {})
    cfg["input"].setdefault("pdb", None)
    cfg["input"].setdefault("mtz", None)
    cfg["input"].setdefault("phenix_params", None)

    cfg.setdefault("output", {})
    cfg["output"].setdefault("directory", ".")
    cfg["output"].setdefault("prefix", "meros")
    cfg["output"].setdefault("modified_pdbs_dir", "modified_pdbs")
    cfg["output"].setdefault("refinement_dir", "refinement_results")
    cfg["output"].setdefault("overwrite", False)

    cfg.setdefault("generation", {})
    cfg["generation"].setdefault("n_replicates", 500)
    cfg["generation"].setdefault("occupancy_range", [0.01, 0.99])
    cfg["generation"].setdefault("bfactor_range", [10, 50])

    cfg.setdefault("refinement", {})
    cfg["refinement"].setdefault("engine", "phenix")
    cfg["refinement"].setdefault("nice_level", 10)
    cfg["refinement"].setdefault("save_logs", True)

    cfg.setdefault("compute", {})
    cfg["compute"].setdefault("mode", "local")
    cfg["compute"].setdefault("n_parallel", 20)
    cfg["compute"].setdefault("slurm", {})
    slurm = cfg["compute"]["slurm"]
    slurm.setdefault("partition", "batch")
    slurm.setdefault("cpus_per_task", 4)
    slurm.setdefault("memory", "8G")
    slurm.setdefault("time", "02:00:00")
    slurm.setdefault("array_batch_size", 20)
    slurm.setdefault("modules", [])
    slurm.setdefault("conda_env", None)
    slurm.setdefault("extra_commands", [])

    cfg.setdefault("plots", {})
    cfg["plots"].setdefault("title", None)
    cfg["plots"].setdefault("dpi", 300)
    cfg["plots"].setdefault("format", "png")
    cfg["plots"].setdefault("individual_group_histograms", True)
    cfg["plots"].setdefault("scatter", {})
    cfg["plots"]["scatter"].setdefault("occupancy_range", [-0.03, 1.03])
    cfg["plots"]["scatter"].setdefault("bfactor_range", [15, 125])
    cfg["plots"].setdefault("histograms", {})
    cfg["plots"]["histograms"].setdefault("occupancy_bins", 100)
    cfg["plots"]["histograms"].setdefault("bfactor_bins", 100)
    cfg["plots"].setdefault("show_legend", True)

    # Assign default colours to groups that lack one
    palette = ["#0072B2", "#60D4B4", "#FF61B4", "#FFB000",
               "#E69F00", "#56B4E9", "#009E73", "#F0E442"]
    for i, (_, info) in enumerate(cfg.get("groups", {}).items()):
        info.setdefault("color", palette[i % len(palette)])
