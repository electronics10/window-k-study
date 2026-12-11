"""Importing this patches mcgpu_sss.load_run_materials (same fix as in sss_run.py).

The run folders' materials/ symlink points at a deleted venv. The wrapper ships
byte-identical tables (md5 matches MCGPU-PET's own sample materials), so read them there.
"""
from pathlib import Path
import mcgpu_pet_wrapper as mpw
import mcgpu_sss as sss

MAT_DIR = Path(mpw.__file__).parent / "materials"


def _load_materials(run_dir, config, verbose=True):
    return [sss.parse_mcgpu_material(MAT_DIR / Path(p).name, verbose)
            for p in config["mcgpu"]["materials"]]


sss.load_run_materials = _load_materials
