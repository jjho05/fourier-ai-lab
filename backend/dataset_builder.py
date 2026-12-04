"""Constructor, persistencia en disco y exportador ZIP de datasets paramétricos de Fourier."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .fourier_engine import (
    CUSTOM_CONTOURS,
    DEFAULT_EXPORT_IMAGE_SIZE,
    IMG_SIZE,
    NUM_POINTS,
    clamp_params,
    ensure_custom_contour_registered,
    evaluate_sample,
    get_family_schema,
    validate_image_size,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,56}$")


def validate_dataset_id(dataset_id: str) -> str:
    clean = (dataset_id or "").strip()
    if not SAFE_ID_RE.match(clean):
        raise ValueError("Identificador de dataset inválido (usa letras, números, '-' o '_', máx 56).")
    return clean


def _dataset_dir(dataset_id: str) -> Path:
    clean = validate_dataset_id(dataset_id)
    d = (DATASETS_DIR / clean).resolve()
    if DATASETS_DIR.resolve() not in d.parents:
        raise ValueError("Ruta de dataset fuera del directorio permitido.")
    return d


def _sample_param_vectors(
    schema: dict[str, Any],
    count: int,
    seed: int,
    custom_ranges: dict[str, tuple[float, float]] | None = None,
) -> list[dict[str, float]]:
    """Genera combinaciones estratificadas (Latin Hypercube simple) sin huecos en el espacio de parámetros."""
    rng = np.random.default_rng(seed)
    params_meta = schema["params"]
    custom_ranges = custom_ranges or {}
    cols: dict[str, np.ndarray] = {}

    for p in params_meta:
        k = p["key"]
        lo = float(p["min"])
        hi = float(p["max"])
        if k in custom_ranges:
            c_lo, c_hi = custom_ranges[k]
            lo = max(lo, min(hi, float(c_lo)))
            hi = max(lo, min(float(p["max"]), float(c_hi)))

        if abs(hi - lo) < 1e-9:
            vals = np.full(count, lo, dtype=np.float64)
        else:
            # Latin Hypercube: dividir [0, 1] en `count` intervalos y permutar
            strata = (np.arange(count, dtype=np.float64) + rng.random(count)) / float(count)
            rng.shuffle(strata)
            vals = lo + strata * (hi - lo)

        if p["is_int"]:
            i_lo = int(math.ceil(lo))
            i_hi = int(math.floor(hi))
            n_cats = max(1, i_hi - i_lo + 1)
            if abs(hi - lo) < 1e-9 or n_cats <= 1:
                vals = np.full(count, float(i_lo), dtype=np.float64)
            else:
                bins = np.floor(strata * n_cats).astype(np.int64)
                bins = np.clip(bins, 0, n_cats - 1)
                vals = (i_lo + bins).astype(np.float64)
        else:
            vals = np.round(lo + strata * (hi - lo), 4)
        cols[k] = vals

    samples: list[dict[str, float]] = []
    for i in range(count):
        samples.append({p["key"]: float(cols[p["key"]][i]) for p in params_meta})
    return samples


def _write_dataset_artifacts(
    ds_dir: Path,
    dataset_id: str,
    schema: dict[str, Any],
    records: list[dict[str, Any]],
    points_arr: np.ndarray,
    images_arr: np.ndarray,
    raw_params_arr: np.ndarray,
    mode: str,
    image_size: int = DEFAULT_EXPORT_IMAGE_SIZE,
) -> dict[str, Any]:
    ds_dir.mkdir(parents=True, exist_ok=True)
    img_dir = ds_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    param_keys = [p["key"] for p in schema["params"]]
    param_mins = np.array([float(p["min"]) for p in schema["params"]], dtype=np.float32)
    param_maxs = np.array([float(p["max"]) for p in schema["params"]], dtype=np.float32)
    span = np.maximum(param_maxs - param_mins, 1e-6)
    x_norm = ((raw_params_arr - param_mins[None, :]) / span[None, :]) * 2.0 - 1.0  # [-1, 1]

    # Guardar metadata.csv
    csv_path = ds_dir / "metadata.csv"
    fieldnames = ["sample_id", "image_file", "family_id", "energy_pct", "formula_str", *param_keys]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {
                "sample_id": rec["sample_id"],
                "image_file": rec["image_file"],
                "family_id": schema["id"],
                "energy_pct": rec["energy_pct"],
                "formula_str": rec["formula_str"],
            }
            for k in param_keys:
                row[k] = rec["params"][k]
            writer.writerow(row)

    # Guardar dataset.jsonl
    jsonl_path = ds_dir / "dataset.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Guardar tensors.npz listo para PyTorch/NumPy
    npz_path = ds_dir / "tensors.npz"
    np.savez_compressed(
        str(npz_path),
        X_params=x_norm.astype(np.float32),
        raw_params=raw_params_arr.astype(np.float32),
        Y_points=points_arr.astype(np.float32),
        Y_images=images_arr.astype(np.float32),
        param_keys=np.array(param_keys),
        param_mins=param_mins,
        param_maxs=param_maxs,
    )

    manifest = {
        "dataset_id": dataset_id,
        "family_id": schema["id"],
        "family_name": schema["name"],
        "category": schema["category"],
        "equation_template": schema["equation_template"],
        "mode": mode,
        "count": len(records),
        "image_size": int(image_size),
        "tensor_image_size": IMG_SIZE,
        "num_points": NUM_POINTS,
        "param_specs": schema["params"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if schema["id"] in CUSTOM_CONTOURS:
        zb = CUSTOM_CONTOURS[schema["id"]]["z_base"]
        manifest["custom_contour_points"] = np.round(np.stack([zb.real, zb.imag], axis=-1), 6).tolist()
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def generate_parametric_dataset(
    family_id: str,
    count: int = 240,
    dataset_id: str | None = None,
    seed: int = 2026,
    custom_ranges: dict[str, tuple[float, float]] | None = None,
    image_size: int = DEFAULT_EXPORT_IMAGE_SIZE,
) -> dict[str, Any]:
    """Genera un dataset completo (PNGs HD + puntos + CSV + JSONL + NPZ) barriendo parámetros."""
    t0 = time.perf_counter()
    count = max(16, min(1500, int(count)))
    image_size = validate_image_size(image_size)
    schema = get_family_schema(family_id)

    if not dataset_id:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_id = f"{family_id}_{count}_{stamp}"
    dataset_id = validate_dataset_id(dataset_id)
    ds_dir = _dataset_dir(dataset_id)
    img_dir = ds_dir / "images"
    if ds_dir.exists():
        for old_png in img_dir.glob("*.png"):
            old_png.unlink(missing_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    param_dicts = _sample_param_vectors(schema, count, seed, custom_ranges)
    param_keys = [p["key"] for p in schema["params"]]

    records: list[dict[str, Any]] = []
    pts_list: list[np.ndarray] = []
    imgs_list: list[np.ndarray] = []
    raw_params_list: list[list[float]] = []

    for i, p_dict in enumerate(param_dicts, 1):
        res = evaluate_sample(family_id, p_dict, hd_size=image_size)
        fname = f"sample_{i:04d}.png"
        png_out = res.get("image_hd", res["image_64"])
        png_out.save(str(img_dir / fname), format="PNG")

        pts_list.append(res["points"])
        imgs_list.append(res["image_array"])
        raw_params_list.append([res["params"][k] for k in param_keys])
        records.append(
            {
                "sample_id": f"sample_{i:04d}",
                "image_file": f"images/{fname}",
                "family_id": family_id,
                "params": res["params"],
                "energy_pct": res["energy_pct"],
                "formula_str": res["formula_str"],
            }
        )

    manifest = _write_dataset_artifacts(
        ds_dir=ds_dir,
        dataset_id=dataset_id,
        schema=schema,
        records=records,
        points_arr=np.stack(pts_list, axis=0),
        images_arr=np.stack(imgs_list, axis=0),
        raw_params_arr=np.asarray(raw_params_list, dtype=np.float32),
        mode="batch_parametric",
        image_size=image_size,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    manifest["generation_ms"] = elapsed_ms
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest": manifest, "preview_samples": records[:24]}


def append_manual_sample(
    dataset_id: str,
    family_id: str,
    raw_params: dict[str, Any],
) -> dict[str, Any]:
    """Guarda una nueva imagen variada manualmente dentro de un dataset acumulativo."""
    dataset_id = validate_dataset_id(dataset_id)
    ds_dir = _dataset_dir(dataset_id)
    schema = get_family_schema(family_id)
    param_keys = [p["key"] for p in schema["params"]]

    records: list[dict[str, Any]] = []
    pts_list: list[np.ndarray] = []
    imgs_list: list[np.ndarray] = []
    raw_params_list: list[list[float]] = []

    manifest_path = ds_dir / "manifest.json"
    npz_path = ds_dir / "tensors.npz"
    jsonl_path = ds_dir / "dataset.jsonl"
    target_image_size = DEFAULT_EXPORT_IMAGE_SIZE

    if manifest_path.exists() and npz_path.exists() and jsonl_path.exists():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev_manifest["family_id"] != family_id:
            raise ValueError(
                f"El dataset '{dataset_id}' pertenece a '{prev_manifest['family_id']}', "
                f"no se puede mezclar con '{family_id}'."
            )
        target_image_size = validate_image_size(prev_manifest.get("image_size", DEFAULT_EXPORT_IMAGE_SIZE))
        with np.load(str(npz_path)) as npz:
            pts_list = list(npz["Y_points"])
            imgs_list = list(npz["Y_images"])
            raw_params_list = [list(row) for row in npz["raw_params"]]
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    res = evaluate_sample(family_id, clamp_params(family_id, raw_params), hd_size=target_image_size)
    idx = len(records) + 1
    img_dir = ds_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    fname = f"sample_{idx:04d}.png"
    res.get("image_hd", res["image_64"]).save(str(img_dir / fname), format="PNG")

    new_rec = {
        "sample_id": f"sample_{idx:04d}",
        "image_file": f"images/{fname}",
        "family_id": family_id,
        "params": res["params"],
        "energy_pct": res["energy_pct"],
        "formula_str": res["formula_str"],
    }
    records.append(new_rec)
    pts_list.append(res["points"])
    imgs_list.append(res["image_array"])
    raw_params_list.append([res["params"][k] for k in param_keys])

    manifest = _write_dataset_artifacts(
        ds_dir=ds_dir,
        dataset_id=dataset_id,
        schema=schema,
        records=records,
        points_arr=np.stack(pts_list, axis=0),
        images_arr=np.stack(imgs_list, axis=0),
        raw_params_arr=np.asarray(raw_params_list, dtype=np.float32),
        mode="interactive_curated",
        image_size=target_image_size,
    )
    return {"manifest": manifest, "added": new_rec}


def list_datasets() -> list[dict[str, Any]]:
    if not DATASETS_DIR.exists():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(DATASETS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        mpath = sub / "manifest.json"
        if sub.is_dir() and mpath.exists():
            try:
                out.append(json.loads(mpath.read_text(encoding="utf-8")))
            except Exception:
                continue
    return out


def get_dataset_details(dataset_id: str, limit: int = 36, offset: int = 0) -> dict[str, Any]:
    ds_dir = _dataset_dir(dataset_id)
    mpath = ds_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Dataset no encontrado: {dataset_id}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("family_id") and manifest.get("custom_contour_points"):
        ensure_custom_contour_registered(
            str(manifest["family_id"]),
            str(manifest.get("family_name") or manifest["family_id"]),
            manifest["custom_contour_points"],
        )
    records: list[dict[str, Any]] = []
    jpath = ds_dir / "dataset.jsonl"
    if jpath.exists():
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    sliced = records[offset : offset + limit]
    return {"manifest": manifest, "samples": sliced, "total": len(records)}


def get_sample_image_path(dataset_id: str, image_name: str) -> Path:
    ds_dir = _dataset_dir(dataset_id)
    clean_name = Path(image_name).name
    if not clean_name.endswith(".png"):
        raise ValueError("Solo se permiten archivos .png")
    target = (ds_dir / "images" / clean_name).resolve()
    if (ds_dir / "images").resolve() not in target.parents or not target.exists():
        raise FileNotFoundError(f"Imagen no encontrada: {clean_name}")
    return target


def inspect_dataset_artifacts(dataset_id: str, limit: int = 12) -> dict[str, Any]:
    """Inspecciona columnas/filas reales de metadata.csv y dimensiones exactas de tensors.npz."""
    ds_dir = _dataset_dir(dataset_id)
    csv_path = ds_dir / "metadata.csv"
    npz_path = ds_dir / "tensors.npz"
    mpath = ds_dir / "manifest.json"
    if not csv_path.exists() or not npz_path.exists() or not mpath.exists():
        raise FileNotFoundError(f"Artefactos incompletos o dataset no encontrado: {dataset_id}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("family_id") and manifest.get("custom_contour_points"):
        ensure_custom_contour_registered(
            str(manifest["family_id"]),
            str(manifest.get("family_name") or manifest["family_id"]),
            manifest["custom_contour_points"],
        )
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        rows = [row for _, row in zip(range(limit), reader)]

    tensor_info: dict[str, dict[str, Any]] = {}
    with np.load(str(npz_path)) as npz:
        for k in npz.files:
            arr = npz[k]
            tensor_info[k] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }

    return {
        "dataset_id": manifest["dataset_id"],
        "family_id": manifest["family_id"],
        "count": manifest["count"],
        "csv_headers": headers,
        "csv_rows": rows,
        "tensors": tensor_info,
    }


def delete_dataset(dataset_id: str) -> dict[str, Any]:
    """Elimina un dataset completo en disco (PNGs, CSV, JSONL, NPZ y manifiesto)."""
    ds_dir = _dataset_dir(dataset_id)
    if not ds_dir.exists():
        raise FileNotFoundError(f"Dataset no encontrado: {dataset_id}")
    shutil.rmtree(ds_dir)
    return {"deleted": validate_dataset_id(dataset_id)}


def export_dataset_zip_bytes(dataset_id: str) -> bytes:
    ds_dir = _dataset_dir(dataset_id)
    if not (ds_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Dataset no encontrado: {dataset_id}")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(ds_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(ds_dir)
                zf.write(str(file_path), arcname=f"{dataset_id}/{rel}")
    return buf.getvalue()


def load_dataset_tensors(dataset_id: str) -> dict[str, Any]:
    ds_dir = _dataset_dir(dataset_id)
    manifest_path = ds_dir / "manifest.json"
    npz_path = ds_dir / "tensors.npz"
    if not manifest_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"Tensores no encontrados para {dataset_id}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(str(npz_path)) as npz:
        return {
            "manifest": manifest,
            "X_params": npz["X_params"].copy(),
            "raw_params": npz["raw_params"].copy(),
            "Y_points": npz["Y_points"].copy(),
            "Y_images": npz["Y_images"].copy(),
            "param_keys": [str(k) for k in npz["param_keys"]],
            "param_mins": npz["param_mins"].copy(),
            "param_maxs": npz["param_maxs"].copy(),
        }
