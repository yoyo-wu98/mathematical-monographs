"""Standalone pytest also works on a basename-only extraction."""
import os
from pathlib import Path
import sys
import tempfile
import shutil

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="",PYTORCH_ENABLE_MPS_FALLBACK="0")
here = Path(__file__).resolve().parent
if (here/"verify_a04.py").is_file() and (here/"attention_guard.py").is_file():
    tmp = tempfile.TemporaryDirectory(prefix="a04_pytest_")
    root = Path(tmp.name)
    drivers = ("r2","run_benchmarks","open_fit","open_plan","replay_open","serial_cost")
    for name in ("__init__","attention_guard","depth_polar","eos_damping","telemetry",*drivers):
        folder = "benchmarks" if name in drivers else "geom_stabilizer"
        p = root/folder/(name+".py")
        p.parent.mkdir(exist_ok=True)
        shutil.copyfile(here/p.name,p)
    for name in ["validation-control.jsonl","validation-transfer.jsonl","alice.bin","oz.bin",
                 "dev.jsonl","selection.json","test.jsonl","serial.jsonl"]:
        p = root/"benchmarks"/("r2" if name.startswith("validation-") else "open")/name
        p.parent.mkdir(exist_ok=True)
        shutil.copyfile(here/name,p)
else:
    root = here.parent
sys.path.insert(0,str(root))
