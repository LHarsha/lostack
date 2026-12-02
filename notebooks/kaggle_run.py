"""Full run on a GPU notebook (Kaggle or Colab).

Kaggle: Accelerator = GPU T4 x2, Internet = on. With two GPUs the two models
run side by side, one per GPU.

Colab: mount Drive and set LOSTACK_OUT to a folder on it, so a dropped
session can be resumed by running the same cell again.

results_small.zip holds the logs and reports without the activation arrays,
which are large.
"""
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

REPO = "https://github.com/LHarsha/lostack.git"
# both can be overridden, e.g. LOSTACK_MODELS=Qwen/Qwen3-4B LOSTACK_PER_TEMPLATE=20
MODELS = os.environ.get("LOSTACK_MODELS", "Qwen/Qwen3-1.7B Qwen/Qwen3-4B").split()
SIZE = ["--per-template", os.environ["LOSTACK_PER_TEMPLATE"]] if "LOSTACK_PER_TEMPLATE" in os.environ else []
OUT = Path(os.environ.get("LOSTACK_OUT", "/kaggle/working"))
ENV = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TRANSFORMERS_VERBOSITY": "error"}


def sh(*cmd, cwd=None, env=ENV, prefix=""):
    print(f"{prefix}$ {' '.join(map(str, cmd))}", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(prefix + line, end="", flush=True)
    if proc.wait():
        raise subprocess.CalledProcessError(proc.returncode, cmd)


zip_lock = threading.Lock()


def zip_small():
    """Copy the logs and reports (no activations) into results_small.zip.
    Called after each model so a session that dies later keeps what finished."""
    with zip_lock:
        small = OUT / "results_small"
        small.mkdir(parents=True, exist_ok=True)
        for run in OUT.glob("*_f*"):
            if run.is_dir():
                dest = small / run.name
                dest.mkdir(parents=True, exist_ok=True)
                for f in run.iterdir():
                    if f.suffix in (".jsonl", ".json"):
                        shutil.copy(f, dest / f.name)
        shutil.make_archive(str(small), "zip", small)
        print("wrote", small.with_suffix(".zip"), flush=True)


def pipeline(model, gpu, failures):
    tag = model.split("/")[-1]
    env = {**ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
    forced, free = OUT / f"{tag}_forced", OUT / f"{tag}_free"
    lostack = [sys.executable, "-m", "lostack"]
    try:
        sh(*lostack, "forced", "--model", model, "--out", forced, *SIZE, cwd="lostack", env=env, prefix=f"[{tag}] ")
        sh(*lostack, "probe", forced, cwd="lostack", env=env, prefix=f"[{tag}] ")
        sh(*lostack, "free", "--model", model, "--out", free, *SIZE, cwd="lostack", env=env, prefix=f"[{tag}] ")
        sh(*lostack, "free-report", free, forced, cwd="lostack", env=env, prefix=f"[{tag}] ")
    except subprocess.CalledProcessError as e:
        failures.append(f"{tag}: {e}")
    zip_small()


if not Path("lostack").exists():
    sh("git", "clone", "--depth", "1", REPO, "lostack")
sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[hf,dev]", cwd="lostack")
sh(sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", cwd="lostack")

import torch

n_gpu = torch.cuda.device_count()
if n_gpu == 0:
    sys.exit("no GPU: turn the accelerator on in the notebook settings")
print(f"{n_gpu} GPU(s): {torch.cuda.get_device_name(0)}", flush=True)

failures = []
if n_gpu >= 2:
    threads = [threading.Thread(target=pipeline, args=(m, i, failures)) for i, m in enumerate(MODELS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
else:
    for m in MODELS:
        pipeline(m, 0, failures)

if failures:
    sys.exit("failed: " + "; ".join(failures))
