"""Same run as kaggle_run.ipynb, as a script.
Kaggle settings: Accelerator = GPU T4 x2, Internet = on."""
import subprocess
import sys

REPO = "https://github.com/LHarsha/lostack.git"
MODELS = ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"]
OUT = "/kaggle/working"


def sh(*cmd, cwd=None):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


sh("git", "clone", "--depth", "1", REPO, "lostack")
sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[hf,dev]", cwd="lostack")
sh(sys.executable, "-m", "pytest", "-q", cwd="lostack")

import torch

if not torch.cuda.is_available():
    sys.exit("no GPU: turn the accelerator on in the notebook settings")

for model in MODELS:
    tag = model.split("/")[-1]
    sh(sys.executable, "-m", "lostack", "forced", "--model", model,
       "--out", f"{OUT}/{tag}_forced", cwd="lostack")
    sh(sys.executable, "-m", "lostack", "probe", f"{OUT}/{tag}_forced", cwd="lostack")
    sh(sys.executable, "-m", "lostack", "free", "--model", model,
       "--out", f"{OUT}/{tag}_free", cwd="lostack")
