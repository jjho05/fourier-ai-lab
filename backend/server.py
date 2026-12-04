"""Servidor FastAPI de Fourier AI Lab: datasets paramétricos e IA generativa PyTorch."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .ai_trainer import (
    clear_dataset_model_state,
    export_inference_bundle_zip_bytes,
    get_benchmark_status,
    get_training_status,
    predict_from_params,
    predict_params_from_image_bytes,
    predict_params_from_points,
    start_scaling_benchmark,
    start_training,
)
from .dataset_builder import (
    DATASETS_DIR,
    append_manual_sample,
    delete_dataset,
    export_dataset_zip_bytes,
    generate_parametric_dataset,
    get_dataset_details,
    get_sample_image_path,
    inspect_dataset_artifacts,
    list_datasets,
)
from .fourier_engine import (
    DEFAULT_EXPORT_IMAGE_SIZE,
    delete_custom_contour,
    evaluate_sample,
    list_families,
    register_contour_from_image_bytes,
    register_contour_from_points,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(title="Fourier AI Lab API", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(WEB_DIR), check_dir=False), name="static")


class PreviewRequest(BaseModel):
    family_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class GenerateDatasetRequest(BaseModel):
    family_id: str
    count: int = Field(default=240, ge=16, le=1500)
    dataset_id: str | None = None
    seed: int = 2026
    image_size: int = DEFAULT_EXPORT_IMAGE_SIZE
    custom_ranges: dict[str, tuple[float, float]] | None = None


class AppendSampleRequest(BaseModel):
    dataset_id: str
    family_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class TrainRequest(BaseModel):
    dataset_id: str
    epochs: int = Field(default=80, ge=15, le=300)
    batch_size: int = Field(default=32, ge=8, le=128)
    lr: float = Field(default=0.003, gt=0.00001, le=0.05)


class PredictRequest(BaseModel):
    dataset_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    latent_noise_std: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 123
    latent_vec: list[float] | None = None


class UploadPointsRequest(BaseModel):
    points: list[list[float]]
    label: str = "Trazo Libre"


class BenchmarkRequest(BaseModel):
    dataset_id: str
    epochs: int = Field(default=45, ge=15, le=120)
    seed: int = 42


class InvertPointsRequest(BaseModel):
    dataset_id: str
    points: list[list[float]]


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/families")
def api_families() -> dict[str, Any]:
    return {"families": list_families()}


@app.post("/api/upload-image")
async def api_upload_image(
    file: UploadFile = File(...),
    label: str = Form("Mi Figura"),
    mode: str = Form("auto"),
    invert: bool = Form(False),
) -> JSONResponse:
    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="La imagen supera el límite de 10 MB.")
    clean_mode = mode if mode in {"auto", "otsu", "adaptive"} else "auto"
    try:
        res = register_contour_from_image_bytes(
            raw,
            label=label or (file.filename or "Figura"),
            mode=clean_mode,
            invert=invert,
        )
        return JSONResponse(res)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload-points")
def api_upload_points(req: UploadPointsRequest) -> dict[str, Any]:
    try:
        return register_contour_from_points(req.points, label=req.label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/custom-contours/{family_id}")
def api_delete_custom_contour(family_id: str) -> dict[str, Any]:
    try:
        removed = delete_custom_contour(family_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Contorno no encontrado: {family_id}")
        return {"deleted": family_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/preview")
def api_preview(req: PreviewRequest) -> dict[str, Any]:
    try:
        res = evaluate_sample(req.family_id, req.params, hd_size=DEFAULT_EXPORT_IMAGE_SIZE)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    buf64 = io.BytesIO()
    res["image_64"].save(buf64, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf64.getvalue()).decode("ascii")

    buf_hd = io.BytesIO()
    res.get("image_hd", res["image_64"]).save(buf_hd, format="PNG")
    b64_hd = "data:image/png;base64," + base64.b64encode(buf_hd.getvalue()).decode("ascii")
    return {
        "family_id": res["family_id"],
        "params": res["params"],
        "points": res["points"].round(4).tolist(),
        "epicycles": res["epicycles"],
        "spectrum": res["spectrum"],
        "formula_str": res["formula_str"],
        "energy_pct": res["energy_pct"],
        "image_b64": b64,
        "hd_image_b64": b64_hd,
    }


@app.post("/api/datasets/generate")
def api_generate_dataset(req: GenerateDatasetRequest) -> dict[str, Any]:
    try:
        return generate_parametric_dataset(
            family_id=req.family_id,
            count=req.count,
            dataset_id=req.dataset_id,
            seed=req.seed,
            custom_ranges=req.custom_ranges,
            image_size=req.image_size,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/append")
def api_append_sample(req: AppendSampleRequest) -> dict[str, Any]:
    try:
        return append_manual_sample(
            dataset_id=req.dataset_id,
            family_id=req.family_id,
            raw_params=req.params,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/datasets")
def api_list_datasets() -> dict[str, Any]:
    return {"datasets": list_datasets()}


@app.get("/api/datasets/{dataset_id}")
def api_get_dataset(dataset_id: str, limit: int = 36, offset: int = 0) -> dict[str, Any]:
    try:
        return get_dataset_details(dataset_id, limit=min(120, max(1, limit)), offset=max(0, offset))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/inspect")
def api_inspect_dataset(dataset_id: str, limit: int = 12) -> dict[str, Any]:
    try:
        return inspect_dataset_artifacts(dataset_id, limit=min(50, max(1, limit)))
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/demo/bootstrap")
def api_bootstrap_demo() -> dict[str, Any]:
    demo_id = "demo_rosa_polar"
    if not (DATASETS_DIR / demo_id / "manifest.json").exists():
        generate_parametric_dataset("rosa_polar", count=320, dataset_id=demo_id, seed=2026, image_size=DEFAULT_EXPORT_IMAGE_SIZE)
    status = get_training_status(demo_id)
    if not status.get("model_ready") and status.get("status") != "running":
        status = start_training(demo_id, epochs=80, batch_size=32, lr=3e-3, seed=42, blocking=False)
    return {"dataset_id": demo_id, "training": status}


@app.delete("/api/datasets/{dataset_id}")
def api_delete_dataset(dataset_id: str) -> dict[str, Any]:
    try:
        res = delete_dataset(dataset_id)
        clear_dataset_model_state(dataset_id)
        return res
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/images/{image_name}")
def api_get_sample_image(dataset_id: str, image_name: str) -> FileResponse:
    try:
        path = get_sample_image_path(dataset_id, image_name)
        return FileResponse(str(path), media_type="image/png")
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/zip")
def api_download_zip(dataset_id: str) -> Response:
    try:
        data = export_dataset_zip_bytes(dataset_id)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{dataset_id}.zip"'},
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/train")
def api_start_train(req: TrainRequest) -> dict[str, Any]:
    try:
        return start_training(
            dataset_id=req.dataset_id,
            epochs=req.epochs,
            batch_size=req.batch_size,
            lr=req.lr,
            blocking=False,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/train/{dataset_id}")
def api_train_status(dataset_id: str) -> dict[str, Any]:
    try:
        return get_training_status(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict[str, Any]:
    try:
        return predict_from_params(
            dataset_id=req.dataset_id,
            raw_params=req.params,
            latent_noise_std=req.latent_noise_std,
            seed=req.seed,
            latent_vec=req.latent_vec,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/invert")
def api_invert_points(req: InvertPointsRequest) -> dict[str, Any]:
    try:
        return predict_params_from_points(dataset_id=req.dataset_id, raw_points=req.points)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/invert-image")
async def api_invert_image(
    dataset_id: str = Form(...),
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    invert: bool = Form(False),
) -> dict[str, Any]:
    raw = await file.read()
    if len(raw) == 0 or len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Imagen inválida o mayor a 10 MB.")
    clean_mode = mode if mode in {"auto", "otsu", "adaptive"} else "auto"
    try:
        return predict_params_from_image_bytes(dataset_id=dataset_id, raw_bytes=raw, mode=clean_mode, invert=invert)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/benchmark")
def api_start_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
    try:
        return start_scaling_benchmark(dataset_id=req.dataset_id, epochs=req.epochs, seed=req.seed, blocking=False)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/benchmark/{dataset_id}")
def api_get_benchmark(dataset_id: str) -> dict[str, Any]:
    try:
        return get_benchmark_status(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/train/{dataset_id}/export")
def api_export_inference_bundle(dataset_id: str) -> Response:
    try:
        data = export_inference_bundle_zip_bytes(dataset_id)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{dataset_id}_pytorch_bundle.zip"'},
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
