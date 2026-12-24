"""Isolated ARM64 Chemical OCSR Bridge (MolScribe + RDKit in `/home/intern/miniforge3/envs/ocsr_arm64`).

Design & Production Safety Guarantees:
1. NEVER modifies or imports into the active `paddleocr_benchmark` Python environment.
2. Runs MolScribe + RDKit inside the isolated `ocsr_arm64` conda environment via bounded
   subprocess JSON IPC (`--ocsr-worker`), releasing all GPU/CPU RAM immediately on exit.
3. Uses RDKit strictly for supporting chemical parsing, valence/sanitization checks,
   canonicalization, ring/heteroatom/formula/charge/stereochemistry analysis — NEVER as
   an OCR engine or sole proof of source fidelity.
4. Supports both single molecular structures and wide multi-structure reaction schemes by
   segmenting horizontal structural clusters along whitespace/arrow gutters before OCSR.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

OCSR_PYTHON = Path("/home/intern/miniforge3/envs/ocsr_arm64/bin/python")
MOLSCRIBE_MODEL_DIR = Path("/mnt/external_ssd/OCR_llama_index/models/molscribe")
MOLSCRIBE_CKPT_PATH = MOLSCRIBE_MODEL_DIR / "swin_base_char_aux_1m.pth"

_BRIDGE_CACHE: dict[str, Any] = {}


def is_ocsr_env_available() -> bool:
    return OCSR_PYTHON.is_file()


def get_ocsr_environment_info(force_refresh: bool = False) -> dict[str, Any]:
    if not force_refresh and "env_info" in _BRIDGE_CACHE:
        return dict(_BRIDGE_CACHE["env_info"])
    if not is_ocsr_env_available():
        info = {
            "available": False,
            "python": str(OCSR_PYTHON),
            "rdkit_version": None,
            "molscribe_available": False,
            "checkpoint_present": MOLSCRIBE_CKPT_PATH.is_file(),
            "checkpoint_path": str(MOLSCRIBE_CKPT_PATH),
            "error": "isolated_ocsr_env_not_found",
        }
        _BRIDGE_CACHE["env_info"] = info
        return dict(info)

    cmd = [
        str(OCSR_PYTHON),
        "-c",
        (
            "import json, rdkit, torch; "
            "ms_ok = False; ms_err = None\n"
            "try:\n"
            "  import molscribe; ms_ok = True\n"
            "except Exception as e:\n"
            "  ms_err = str(e)\n"
            "print(json.dumps({"
            "'rdkit_version': rdkit.__version__, "
            "'torch_version': torch.__version__, "
            "'cuda_available': bool(torch.cuda.is_available()), "
            "'molscribe_available': ms_ok, "
            "'molscribe_error': ms_err"
            "}))"
        ),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            raw = json.loads(proc.stdout.strip().splitlines()[-1])
            info = {
                "available": bool(raw.get("rdkit_version")) and bool(raw.get("molscribe_available")),
                "python": str(OCSR_PYTHON),
                "rdkit_version": raw.get("rdkit_version"),
                "torch_version": raw.get("torch_version"),
                "cuda_available": raw.get("cuda_available"),
                "molscribe_available": bool(raw.get("molscribe_available")),
                "checkpoint_present": MOLSCRIBE_CKPT_PATH.is_file(),
                "checkpoint_path": str(MOLSCRIBE_CKPT_PATH),
                "error": raw.get("molscribe_error"),
            }
        else:
            info = {
                "available": False,
                "python": str(OCSR_PYTHON),
                "rdkit_version": None,
                "molscribe_available": False,
                "checkpoint_present": MOLSCRIBE_CKPT_PATH.is_file(),
                "checkpoint_path": str(MOLSCRIBE_CKPT_PATH),
                "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[:240],
            }
    except Exception as exc:
        info = {
            "available": False,
            "python": str(OCSR_PYTHON),
            "rdkit_version": None,
            "molscribe_available": False,
            "checkpoint_present": MOLSCRIBE_CKPT_PATH.is_file(),
            "checkpoint_path": str(MOLSCRIBE_CKPT_PATH),
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }
    _BRIDGE_CACHE["env_info"] = info
    return dict(info)


def validate_smiles_batch_rdkit(smiles_list: list[str], timeout: int = 30) -> list[dict[str, Any]]:
    """Run RDKit supporting chemical validation & canonicalization inside `ocsr_arm64`.
    NOTE: RDKit validates chemical syntax/valence/sanitization ONLY — never source fidelity."""
    if not smiles_list:
        return []
    if not is_ocsr_env_available():
        return [
            {"input_smiles": s, "rdkit_valid": None, "error": "ocsr_env_unavailable"}
            for s in smiles_list
        ]

    payload = {"action": "validate_smiles", "smiles": list(smiles_list)}
    try:
        proc = subprocess.run(
            [str(OCSR_PYTHON), str(Path(__file__).resolve()), "--ocsr-worker"],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            return data.get("results", [])
    except Exception as exc:
        return [{"input_smiles": s, "rdkit_valid": None, "error": str(exc)[:160]} for s in smiles_list]
    return [{"input_smiles": s, "rdkit_valid": None, "error": "rdkit_worker_failed"} for s in smiles_list]


def run_molscribe_ocsr_on_crops(
    crop_paths: list[str],
    *,
    use_cuda: bool = True,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run MolScribe OCSR + RDKit supporting validation on a list of 300-DPI diagram crops
    in a single isolated `ocsr_arm64` subprocess."""
    if not crop_paths:
        return {"available": is_ocsr_env_available(), "engine": None, "diagrams": []}
    if not is_ocsr_env_available() or not MOLSCRIBE_CKPT_PATH.is_file():
        return {
            "available": False,
            "engine": None,
            "error": "ocsr_env_or_checkpoint_missing",
            "diagrams": [],
        }

    payload = {
        "action": "ocsr_crops",
        "crop_paths": [str(p) for p in crop_paths],
        "checkpoint_path": str(MOLSCRIBE_CKPT_PATH),
        "use_cuda": bool(use_cuda),
    }
    try:
        proc = subprocess.run(
            [str(OCSR_PYTHON), str(Path(__file__).resolve()), "--ocsr-worker"],
            input=json.dumps(payload, ensure_ascii=False),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "available": False,
            "engine": None,
            "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:],
            "diagrams": [],
        }
    except Exception as exc:
        return {
            "available": False,
            "engine": None,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "diagrams": [],
        }


# ---------------------------------------------------------------------------
# Isolated worker entry point (executed ONLY inside `ocsr_arm64` Python!)
# ---------------------------------------------------------------------------

def _rdkit_inspect_smiles(smi: str) -> dict[str, Any]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    raw = (smi or "").strip()
    if not raw:
        return {"input_smiles": raw, "rdkit_valid": False, "error": "empty_smiles"}
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        return {"input_smiles": raw, "rdkit_valid": False, "error": "rdkit_parse_or_valence_failed"}

    canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    ring_info = mol.GetRingInfo()
    num_rings = int(ring_info.NumRings())
    arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    hetero_rings = int(rdMolDescriptors.CalcNumHeterocycles(mol))
    formal_charge = int(Chem.GetFormalCharge(mol))
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    heavy_atoms = int(mol.GetNumHeavyAtoms())
    formula = rdMolDescriptors.CalcMolFormula(mol)
    return {
        "input_smiles": raw,
        "canonical_smiles": canon,
        "rdkit_valid": True,
        "molecular_formula": formula,
        "heavy_atoms": heavy_atoms,
        "num_rings": num_rings,
        "aromatic_rings": arom_rings,
        "heterocycles": hetero_rings,
        "formal_charge": formal_charge,
        "stereocenters": chiral_centers,
        "validation_scope": "chemical_syntax_and_valence_only_not_source_fidelity",
    }


def _segment_reaction_subcrops(img_path: str) -> tuple[bool, list[tuple[str, Any, list[int]]]]:
    """Detect whether a 300-DPI diagram crop contains multiple horizontally-arranged molecular
    structures (reaction scheme) by locating vertical whitespace gutters / thin arrow bridges.
    Returns `(is_reaction_scheme, [(label, PIL_Image, [x0, y0, x1, y1]), ...])`."""
    import numpy as np
    from PIL import Image

    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img.convert("L"))
    ink = arr < 235

    # Horizontal projection of ink density per column
    col_ink = ink.sum(axis=0)
    # A molecular ring/structure spans a substantial fraction of vertical height (>= 18% of h);
    # arrows / plus signs / short labels occupy much less vertical ink per column!
    row_span = np.zeros(w, dtype=np.int32)
    for x in range(w):
        ys = np.nonzero(ink[:, x])[0]
        if ys.size >= 4:
            row_span[x] = int(ys[-1] - ys[0] + 1)

    # Identify candidate dense vertical bands (structures vs arrows/gutters)
    is_struct_col = (col_ink >= max(4, int(h * 0.04))) & (row_span >= max(24, int(h * 0.28)))

    # Close tiny internal gaps (up to 4% of width or 28 px) inside a single molecule
    gap_tol = max(20, min(55, int(w * 0.035)))
    runs: list[list[int]] = []
    in_run = False
    start = 0
    for x in range(w):
        if is_struct_col[x] and not in_run:
            start = x
            in_run = True
        elif not is_struct_col[x] and in_run:
            if runs and start - runs[-1][1] <= gap_tol:
                runs[-1][1] = x - 1
            else:
                runs.append([start, x - 1])
            in_run = False
    if in_run:
        if runs and start - runs[-1][1] <= gap_tol:
            runs[-1][1] = w - 1
        else:
            runs.append([start, w - 1])

    # Keep only substantial horizontal segments (wide enough to be a molecular structure, >= 65 px)
    struct_runs = [r for r in runs if (r[1] - r[0]) >= max(65, int(h * 0.35))]
    is_scheme = (len(struct_runs) >= 2) or (w / max(1, h) >= 2.15 and len(struct_runs) >= 1)

    crops: list[tuple[str, Any, list[int]]] = []
    if len(struct_runs) >= 2:
        for idx, (x0, x1) in enumerate(struct_runs):
            px0 = max(0, x0 - 12)
            px1 = min(w, x1 + 12)
            sub_ink = ink[:, px0:px1]
            ys = np.nonzero(sub_ink.any(axis=1))[0]
            if ys.size < 10:
                continue
            py0 = max(0, int(ys[0]) - 10)
            py1 = min(h, int(ys[-1]) + 10)
            sub_img = img.crop((px0, py0, px1, py1))
            crops.append((f"sub_molecule_{idx + 1}", sub_img, [px0, py0, px1, py1]))
    else:
        crops.append(("full_diagram", img, [0, 0, w, h]))
    return is_scheme, crops


def _run_worker_main() -> None:
    raw_in = sys.stdin.read()
    req = json.loads(raw_in)
    action = req.get("action")

    if action == "validate_smiles":
        out = [_rdkit_inspect_smiles(s) for s in req.get("smiles", [])]
        print(json.dumps({"ok": True, "results": out}, ensure_ascii=False))
        return

    if action == "ocsr_crops":
        import tempfile
        import torch
        import rdkit
        from molscribe import MolScribe

        # PyTorch 2.6+ defaults weights_only=True; MolScribe checkpoints store argparse Namespace.
        _orig_load = torch.load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(*args, **kwargs)

        torch.load = _compat_load

        ckpt = req["checkpoint_path"]
        device = torch.device("cuda" if (req.get("use_cuda") and torch.cuda.is_available()) else "cpu")
        model = MolScribe(ckpt, device=device)

        diagrams_out = []
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_dir = Path(tmpd)
            for idx, cpath in enumerate(req.get("crop_paths", [])):
                if not Path(cpath).is_file():
                    diagrams_out.append({"crop_path": cpath, "error": "file_not_found", "structures": []})
                    continue
                is_scheme, subcrops = _segment_reaction_subcrops(cpath)
                sub_results = []
                for s_idx, (label, sub_img, bbox_px) in enumerate(subcrops):
                    tmp_png = tmp_dir / f"d{idx}_s{s_idx}.png"
                    sub_img.save(str(tmp_png))
                    pred = model.predict_image_file(str(tmp_png), return_atoms_bonds=False, return_confidence=True)
                    smi = (pred.get("smiles") or "").strip()
                    conf = float(pred.get("confidence", 0.0) or 0.0)
                    rd_info = _rdkit_inspect_smiles(smi)
                    sub_results.append({
                        "segment_label": label,
                        "bbox_px": bbox_px,
                        "raw_smiles": smi,
                        "molscribe_confidence": round(conf, 4),
                        "rdkit": rd_info,
                    })
                diagrams_out.append({
                    "crop_path": cpath,
                    "is_reaction_scheme": is_scheme,
                    "segments_detected": len(sub_results),
                    "structures": sub_results,
                })

        print(json.dumps({
            "available": True,
            "engine": f"MolScribe-1.1.1 + RDKit-{rdkit.__version__} (isolated ocsr_arm64, device={device.type})",
            "rdkit_version": rdkit.__version__,
            "device": device.type,
            "diagrams": diagrams_out,
        }, ensure_ascii=False))
        return

    print(json.dumps({"ok": False, "error": f"unknown_action:{action}"}))


if __name__ == "__main__":
    if "--ocsr-worker" in sys.argv:
        _run_worker_main()
    else:
        print(json.dumps(get_ocsr_environment_info(force_refresh=True), indent=2))
