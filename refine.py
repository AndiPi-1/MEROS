"""MEROS — Refinement orchestration (local multiprocessing and SLURM)."""

import copy
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from functools import partial

import yaml


def run(config, config_path):
    """Run refinement in local or SLURM mode."""
    mode = config["compute"]["mode"]
    if mode == "local":
        _run_local(config)
    elif mode == "slurm":
        _prepare_slurm(config, config_path)
    else:
        print(f"❌ Unknown compute mode: '{mode}'. Use 'local' or 'slurm'.")
        sys.exit(1)


def run_single(config, index):
    """Refine a single modified PDB (called by SLURM array tasks)."""
    _refine_one(config, index)


# ── local mode ────────────────────────────────────────────────────────────

def _run_local(config):
    """Run all refinements locally with a multiprocessing pool."""
    engine = config["refinement"]["engine"]
    if engine == "phenix" and not shutil.which("phenix.refine"):
        print("❌ phenix.refine not found on PATH. Load the phenix module first.")
        sys.exit(1)

    n = config["generation"]["n_replicates"]
    n_parallel = config["compute"]["n_parallel"]

    print(f"Running {n} refinements locally (max {n_parallel} parallel) ...")

    worker = partial(_refine_one, config)
    with multiprocessing.Pool(processes=n_parallel) as pool:
        pool.map(worker, range(1, n + 1))

    print(f"✅ Refinement complete — results in '{config['output']['refinement_dir']}'")


# ── single refinement ─────────────────────────────────────────────────────

def _refine_one(config, index):
    """Run refinement for a single modified PDB."""
    gen = config["generation"]
    out = config["output"]
    inp = config["input"]

    width = max(3, len(str(gen["n_replicates"])))
    base = f"modified_{index:0{width}}"

    work = os.path.abspath(out["directory"])
    pdb_dir = os.path.join(work, out["modified_pdbs_dir"])
    refine_dir = os.path.join(work, out["refinement_dir"])
    out_dir = os.path.join(refine_dir, base)
    os.makedirs(out_dir, exist_ok=True)

    pdb_path = os.path.join(pdb_dir, f"{base}.pdb")
    if not os.path.isfile(pdb_path):
        print(f"  ✗ {base}: PDB not found")
        return

    mtz = inp["mtz"]
    mtz_path = mtz if os.path.isabs(mtz) else os.path.join(work, mtz)

    refinement = config["refinement"]
    engine = refinement["engine"]
    nice_level = refinement.get("nice_level", 0)
    is_slurm = config["compute"]["mode"] == "slurm"
    save_logs = refinement.get("save_logs", True)

    if engine == "phenix":
        refined_prefix = os.path.join(os.path.abspath(out_dir),
                                      f"{base}_refined")
        cmd = []
        if nice_level and nice_level > 0 and not is_slurm:
            cmd.extend(["nice", "-n", str(nice_level)])
        cmd.extend([
            "phenix.refine",
            os.path.abspath(pdb_path),
            mtz_path,
            f"output.prefix={refined_prefix}",
        ])
        params = inp.get("phenix_params")
        if params:
            cmd.append(params if os.path.isabs(params) else os.path.abspath(params))
    else:
        print(f"  ✗ {base}: unsupported engine '{engine}'")
        return

    try:
        if save_logs:
            stdout_log = os.path.join(out_dir, "stdout.log")
            stderr_log = os.path.join(out_dir, "stderr.log")
            with open(stdout_log, "w") as fout, open(stderr_log, "w") as ferr:
                subprocess.run(cmd, check=True, stdout=fout, stderr=ferr,
                               text=True, cwd=out_dir)
        else:
            subprocess.run(cmd, check=True, capture_output=True, text=True,
                           cwd=out_dir)
        print(f"  ✓ {base}")
    except subprocess.CalledProcessError as e:
        msg = (e.stderr or "")[:200]
        print(f"  ✗ {base}: {msg}")


# ── SLURM mode ────────────────────────────────────────────────────────────

def _prepare_slurm(config, config_path):
    """Write a SLURM array-job script for batch refinement."""
    slurm = config["compute"]["slurm"]
    n = config["generation"]["n_replicates"]
    work_dir = os.path.abspath(config["output"]["directory"])
    meros_dir = os.path.dirname(os.path.abspath(__file__))

    # Write a self-contained config for SLURM array tasks.
    # In multi-dataset mode the original config_path contains all datasets,
    # so we always write a resolved per-directory config to disk.
    slurm_cfg = copy.deepcopy(config)
    slurm_cfg.pop("datasets", None)
    slurm_cfg["output"]["directory"] = work_dir
    for key in ("pdb", "mtz", "phenix_params"):
        val = slurm_cfg["input"].get(key)
        if val and not os.path.isabs(val):
            slurm_cfg["input"][key] = os.path.join(work_dir, val)
    slurm_config_path = os.path.join(work_dir, "meros_slurm_config.yaml")
    with open(slurm_config_path, "w") as f:
        yaml.dump(slurm_cfg, f, default_flow_style=False, sort_keys=False)
    abs_config = os.path.abspath(slurm_config_path)

    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=meros_refine",
        f"#SBATCH --partition={slurm['partition']}",
        f"#SBATCH --cpus-per-task={slurm['cpus_per_task']}",
        f"#SBATCH --mem={slurm['memory']}",
        f"#SBATCH --time={slurm['time']}",
        f"#SBATCH --array=1-{n}%{slurm['array_batch_size']}",
        f"#SBATCH --output={work_dir}/slurm_meros_%A_%a.out",
        f"#SBATCH --error={work_dir}/slurm_meros_%A_%a.err",
        "",
    ]
    for mod in slurm.get("modules", []):
        lines.append(f"module load {mod}")
    if slurm.get("conda_env"):
        lines.append(f"conda activate {slurm['conda_env']}")
    for cmd in slurm.get("extra_commands", []):
        lines.append(cmd)
    lines.append("")
    lines.append(f"cd {work_dir}")
    lines.append(f"python {meros_dir}/meros.py {abs_config} --refine-single $SLURM_ARRAY_TASK_ID")
    lines.append("")

    script_path = os.path.join(work_dir, "meros_slurm_refine.sh")
    with open(script_path, "w") as f:
        f.write("\n".join(lines))

    print(f"✅ SLURM script written: {script_path}")

    # ── auto-submit ───────────────────────────────────────────────────────
    print(f"   Submitting: sbatch {script_path}")
    try:
        result = subprocess.run(
            ["sbatch", script_path],
            check=True, capture_output=True, text=True,
        )
    except FileNotFoundError:
        print("❌ 'sbatch' not found — submit manually:")
        print(f"   sbatch {script_path}")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"❌ sbatch failed: {e.stderr.strip()}")
        sys.exit(1)

    # Parse job ID from "Submitted batch job 12345"
    output = result.stdout.strip()
    print(f"   {output}")
    try:
        job_id = output.split()[-1]
        int(job_id)  # validate it's numeric
    except (IndexError, ValueError):
        print("❌ Could not parse SLURM job ID from sbatch output.")
        sys.exit(1)

    # ── poll until all array tasks are done ───────────────────────────────
    print(f"   Waiting for SLURM job {job_id} to finish ...", flush=True)
    poll_interval = 30  # seconds between squeue checks
    while True:
        check = subprocess.run(
            ["squeue", "--job", job_id, "--noheader"],
            capture_output=True, text=True,
        )
        if check.returncode != 0 or not check.stdout.strip():
            break
        running = len(check.stdout.strip().splitlines())
        print(f"   ... {running} task(s) still running", flush=True)
        time.sleep(poll_interval)

    print(f"✅ SLURM job {job_id} complete — proceeding to analysis.")
