"""Red generativa neuro-espectral condicional en PyTorch (CVAE + IFFT + CNN + Inversor)."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dataset_builder import load_dataset_tensors, validate_dataset_id
from .fourier_engine import (
    DEFAULT_EXPORT_IMAGE_SIZE,
    IMG_SIZE,
    NUM_POINTS,
    clamp_params,
    compute_spectrum_bars,
    evaluate_sample,
    extract_contour_from_image_bytes,
    normalize_polyline_points,
    render_curve_image,
)
from .model_arch import MAX_HARMONIC, ConditionalFourierGenerator

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_ARCH_PATH = Path(__file__).resolve().parent / "model_arch.py"


def _select_training_device() -> torch.device:
    """Selecciona Apple Silicon MPS si está disponible para acelerar el entrenamiento."""
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainingJobState:
    dataset_id: str
    status: str = "idle"  # idle | running | completed | error
    epochs: int = 80
    current_epoch: int = 0
    history: list[dict[str, float]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    error: str | None = None


@dataclass
class BenchmarkJobState:
    dataset_id: str
    status: str = "idle"  # idle | running | completed | error
    current_step: int = 0
    total_steps: int = 3
    points: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    error: str | None = None


_LOCK = threading.Lock()
_JOBS: dict[str, TrainingJobState] = {}
_BENCH_JOBS: dict[str, BenchmarkJobState] = {}
_LOADED_MODELS: dict[str, dict[str, Any]] = {}


def clear_dataset_model_state(dataset_id: str) -> None:
    """Limpia estado en memoria y checkpoint de disco al borrar un dataset."""
    dataset_id = validate_dataset_id(dataset_id)
    with _LOCK:
        _JOBS.pop(dataset_id, None)
        _BENCH_JOBS.pop(dataset_id, None)
        _LOADED_MODELS.pop(dataset_id, None)
    (MODELS_DIR / f"{dataset_id}.pt").unlink(missing_ok=True)
    (MODELS_DIR / f"{dataset_id}.bench.json").unlink(missing_ok=True)


def _image_reconstruction_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Combina L1 + BCE + Soft Dice para trazos nítidos en imágenes 64×64 dispersas."""
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1e-4
    soft_dice = (1.0 - (2.0 * inter + 1e-4) / denom).mean()
    return (
        0.55 * F.l1_loss(probs, target)
        + 0.25 * F.binary_cross_entropy_with_logits(logits, target)
        + 0.45 * soft_dice
    )


def _compute_metrics_snapshot(
    pred_pts: torch.Tensor,
    true_pts: torch.Tensor,
    pred_logits: torch.Tensor,
    true_imgs: torch.Tensor,
    pred_inv_x: torch.Tensor,
    true_x: torch.Tensor,
) -> dict[str, float]:
    pt_err_norm = torch.sqrt(((pred_pts - true_pts) ** 2).sum(dim=-1) + 1e-12).mean().item()
    pt_err_px_256 = pt_err_norm * (256.0 * 0.43)

    pred_prob = torch.sigmoid(pred_logits)
    pred_mask = pred_prob > 0.35
    true_mask = true_imgs > 0.25
    inter = float((pred_mask & true_mask).sum().item())
    union = float((pred_mask | true_mask).sum().item())
    iou = (inter / union * 100.0) if union > 0 else 100.0
    inv_mae = float(torch.abs(pred_inv_x - true_x).mean().item())
    return {
        "point_error_px": round(pt_err_px_256, 2),
        "image_iou_pct": round(iou, 2),
        "inv_mae": round(inv_mae, 4),
    }


def _train_single_split(
    X_tr: torch.Tensor,
    P_tr: torch.Tensor,
    I_tr: torch.Tensor,
    X_va: torch.Tensor,
    P_va: torch.Tensor,
    I_va: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    progress_cb: Callable[[int, dict[str, float]], None] | None = None,
) -> tuple[ConditionalFourierGenerator, list[dict[str, float]], dict[str, Any]]:
    """Entrena una instancia de ConditionalFourierGenerator sobre una partición dada."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    param_dim = int(X_tr.shape[1])
    model = ConditionalFourierGenerator(param_dim=param_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    with torch.no_grad():
        C_tr_re, C_tr_im = model.dft_coeffs(P_tr)

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_row: dict[str, float] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        ep_perm = torch.randperm(len(X_tr), device=device)
        tr_losses: list[float] = []

        for start in range(0, len(X_tr), batch_size):
            b = ep_perm[start : start + batch_size]
            bx, bp, bi = X_tr[b], P_tr[b], I_tr[b]
            b_re, b_im = C_tr_re[b], C_tr_im[b]
            optimizer.zero_grad()

            use_encoder = (ep <= int(epochs * 0.55)) and ((ep % 2) == 1)
            out = model(bx, y_pts=bp if use_encoder else None)

            loss_pts = F.smooth_l1_loss(out["pred_pts"], bp, beta=0.04)
            loss_spec = F.smooth_l1_loss(out["c_re"], b_re, beta=0.02) + F.smooth_l1_loss(out["c_im"], b_im, beta=0.02)
            loss_diff = F.l1_loss(out["pred_pts"][:, 1:] - out["pred_pts"][:, :-1], bp[:, 1:] - bp[:, :-1])
            loss_img = _image_reconstruction_loss(out["img_logits"], bi)

            # Entrenar cabeza inversa simultáneamente con ruido leve para trazos a mano
            bp_aug = bp + (0.014 * torch.randn_like(bp))
            inv_pred = model.invert_params(bp_aug)
            loss_inv = F.smooth_l1_loss(inv_pred, bx, beta=0.10)

            loss = 3.8 * loss_pts + 3.0 * loss_spec + 1.1 * loss_diff + 1.05 * loss_img + 1.4 * loss_inv
            if use_encoder:
                kl = -0.5 * torch.mean(1.0 + out["logvar"] - out["mu"].pow(2) - out["logvar"].exp())
                loss = loss + 0.008 * kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_va, y_pts=None)
            val_inv = model.invert_params(P_va)
            v_pts = F.smooth_l1_loss(val_out["pred_pts"], P_va, beta=0.04)
            v_img = _image_reconstruction_loss(val_out["img_logits"], I_va)
            val_loss = float((4.0 * v_pts + v_img).item())
            snap = _compute_metrics_snapshot(val_out["pred_pts"], P_va, val_out["img_logits"], I_va, val_inv, X_va)

        row = {
            "epoch": ep,
            "train_loss": round(float(np.mean(tr_losses)), 4),
            "val_loss": round(val_loss, 4),
            "point_error_px": snap["point_error_px"],
            "image_iou_pct": snap["image_iou_pct"],
            "inv_mae": snap["inv_mae"],
        }
        history.append(row)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_row = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if progress_cb is not None:
            progress_cb(ep, row)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    chosen = best_row or history[-1]
    elapsed_sec = round(time.perf_counter() - t0, 2)
    metrics = {
        "train_samples": int(len(X_tr)),
        "val_samples": int(len(X_va)),
        "epochs": epochs,
        "best_epoch": chosen["epoch"],
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": chosen["val_loss"],
        "val_point_error_px": chosen["point_error_px"],
        "val_image_iou_pct": chosen["image_iou_pct"],
        "val_inv_mae": chosen["inv_mae"],
        "elapsed_sec": elapsed_sec,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "device": device.type,
    }
    return model, history, metrics


def _train_worker(dataset_id: str, epochs: int, batch_size: int, lr: float, seed: int) -> None:
    t0 = time.perf_counter()
    try:
        bundle = load_dataset_tensors(dataset_id)
        X_np = bundle["X_params"]
        pts_np = bundle["Y_points"]
        imgs_np = bundle["Y_images"]
        n_samples, param_dim = X_np.shape
        if n_samples < 12:
            raise ValueError("Se necesitan al menos 12 muestras en el dataset para entrenar y validar.")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_samples)
        val_count = max(3, min(n_samples // 5, int(round(n_samples * 0.15))))
        val_idx = perm[:val_count]
        train_idx = perm[val_count:]

        device = _select_training_device()
        X_tr = torch.from_numpy(X_np[train_idx]).to(device)
        P_tr = torch.from_numpy(pts_np[train_idx]).to(device)
        I_tr = torch.from_numpy(imgs_np[train_idx]).to(device)
        X_va = torch.from_numpy(X_np[val_idx]).to(device)
        P_va = torch.from_numpy(pts_np[val_idx]).to(device)
        I_va = torch.from_numpy(imgs_np[val_idx]).to(device)

        def on_epoch(ep: int, row: dict[str, float]) -> None:
            with _LOCK:
                st = _JOBS[dataset_id]
                st.current_epoch = ep
                st.history.append(row)
                st.elapsed_sec = round(time.perf_counter() - t0, 2)

        model, train_history, final_metrics = _train_single_split(
            X_tr=X_tr,
            P_tr=P_tr,
            I_tr=I_tr,
            X_va=X_va,
            P_va=P_va,
            I_va=I_va,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
            device=device,
            progress_cb=on_epoch,
        )

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = MODELS_DIR / f"{dataset_id}.pt"
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        family_id_str = str(bundle["manifest"]["family_id"])
        default_map = clamp_params(family_id_str, {})
        payload = {
            "state_dict": cpu_state,
            "arch_version": 2,
            "param_dim": param_dim,
            "max_harmonic": MAX_HARMONIC,
            "param_keys": bundle["param_keys"],
            "param_mins": bundle["param_mins"],
            "param_maxs": bundle["param_maxs"],
            "param_defaults": np.asarray([default_map.get(k, 0.0) for k in bundle["param_keys"]], dtype=np.float32),
            "family_id": family_id_str,
            "metrics": final_metrics,
            "history": train_history[-120:],
        }
        torch.save(payload, str(ckpt_path))
        model_cpu = ConditionalFourierGenerator(param_dim=param_dim, max_harmonic=MAX_HARMONIC)
        model_cpu.load_state_dict(cpu_state)
        model_cpu.eval()

        with _LOCK:
            _LOADED_MODELS[dataset_id] = {
                "model": model_cpu,
                "meta": payload,
            }
            st = _JOBS[dataset_id]
            st.status = "completed"
            st.metrics = final_metrics
            st.elapsed_sec = final_metrics["elapsed_sec"]
    except Exception as exc:
        with _LOCK:
            st = _JOBS[dataset_id]
            st.status = "error"
            st.error = str(exc)
            st.elapsed_sec = round(time.perf_counter() - t0, 2)


def start_training(
    dataset_id: str,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 3e-3,
    seed: int = 42,
    blocking: bool = False,
) -> dict[str, Any]:
    """Inicia el entrenamiento neuro-espectral en PyTorch (en hilo o síncrono para tests)."""
    dataset_id = validate_dataset_id(dataset_id)
    epochs = max(15, min(300, int(epochs)))
    batch_size = max(8, min(128, int(batch_size)))

    with _LOCK:
        cur = _JOBS.get(dataset_id)
        if cur and cur.status == "running":
            return get_training_status(dataset_id)
        _JOBS[dataset_id] = TrainingJobState(dataset_id=dataset_id, status="running", epochs=epochs)

    if blocking:
        _train_worker(dataset_id, epochs, batch_size, lr, seed)
    else:
        th = threading.Thread(
            target=_train_worker,
            args=(dataset_id, epochs, batch_size, lr, seed),
            daemon=True,
        )
        th.start()
    return get_training_status(dataset_id)


def get_training_status(dataset_id: str) -> dict[str, Any]:
    dataset_id = validate_dataset_id(dataset_id)
    with _LOCK:
        st = _JOBS.get(dataset_id)
        if st is not None:
            return {
                "dataset_id": st.dataset_id,
                "status": st.status,
                "epochs": st.epochs,
                "current_epoch": st.current_epoch,
                "history": st.history[-120:],
                "metrics": st.metrics,
                "elapsed_sec": st.elapsed_sec,
                "error": st.error,
                "model_ready": st.status == "completed" or (MODELS_DIR / f"{dataset_id}.pt").exists(),
            }

    ckpt = MODELS_DIR / f"{dataset_id}.pt"
    if ckpt.exists():
        meta = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        return {
            "dataset_id": dataset_id,
            "status": "completed",
            "epochs": meta["metrics"].get("epochs", 0),
            "current_epoch": meta["metrics"].get("epochs", 0),
            "history": list(meta.get("history", [])),
            "metrics": meta["metrics"],
            "elapsed_sec": meta["metrics"].get("elapsed_sec", 0.0),
            "error": None,
            "model_ready": True,
        }
    return {
        "dataset_id": dataset_id,
        "status": "idle",
        "epochs": 0,
        "current_epoch": 0,
        "history": [],
        "metrics": {},
        "elapsed_sec": 0.0,
        "error": None,
        "model_ready": False,
    }


def _benchmark_worker(dataset_id: str, epochs: int, seed: int) -> None:
    t0 = time.perf_counter()
    try:
        bundle = load_dataset_tensors(dataset_id)
        X_np = bundle["X_params"]
        pts_np = bundle["Y_points"]
        imgs_np = bundle["Y_images"]
        n_samples = len(X_np)
        if n_samples < 20:
            raise ValueError("El benchmark de escalamiento requiere al menos 20 muestras en el dataset.")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_samples)
        val_count = max(4, min(n_samples // 4, int(round(n_samples * 0.20))))
        val_idx = perm[:val_count]
        pool_idx = perm[val_count:]

        n_pool = len(pool_idx)
        raw_sizes = [max(10, int(round(n_pool * 0.25))), max(16, int(round(n_pool * 0.60))), n_pool]
        # Asegurar tamaños estrictamente crecientes si el dataset es chico
        sizes: list[int] = []
        for sz in raw_sizes:
            if not sizes or sz > sizes[-1]:
                sizes.append(sz)

        with _LOCK:
            _BENCH_JOBS[dataset_id].total_steps = len(sizes)

        device = _select_training_device()
        X_va = torch.from_numpy(X_np[val_idx]).to(device)
        P_va = torch.from_numpy(pts_np[val_idx]).to(device)
        I_va = torch.from_numpy(imgs_np[val_idx]).to(device)

        points_out: list[dict[str, Any]] = []
        for step_idx, sub_n in enumerate(sizes, 1):
            sub_idx = pool_idx[:sub_n]
            X_tr = torch.from_numpy(X_np[sub_idx]).to(device)
            P_tr = torch.from_numpy(pts_np[sub_idx]).to(device)
            I_tr = torch.from_numpy(imgs_np[sub_idx]).to(device)

            _, _, metrics = _train_single_split(
                X_tr=X_tr,
                P_tr=P_tr,
                I_tr=I_tr,
                X_va=X_va,
                P_va=P_va,
                I_va=I_va,
                epochs=epochs,
                batch_size=min(32, max(8, sub_n // 3)),
                lr=3.5e-3,
                seed=seed + step_idx,
                device=device,
            )
            points_out.append(
                {
                    "train_samples": int(sub_n),
                    "val_samples": int(val_count),
                    "val_point_error_px": metrics["val_point_error_px"],
                    "val_image_iou_pct": metrics["val_image_iou_pct"],
                    "val_inv_mae": metrics["val_inv_mae"],
                    "elapsed_sec": metrics["elapsed_sec"],
                }
            )
            with _LOCK:
                bst = _BENCH_JOBS[dataset_id]
                bst.current_step = step_idx
                bst.points = list(points_out)
                bst.elapsed_sec = round(time.perf_counter() - t0, 2)

        total_elapsed = round(time.perf_counter() - t0, 2)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        bench_payload = {
            "dataset_id": dataset_id,
            "status": "completed",
            "current_step": len(sizes),
            "total_steps": len(sizes),
            "points": list(points_out),
            "elapsed_sec": total_elapsed,
            "error": None,
        }
        (MODELS_DIR / f"{dataset_id}.bench.json").write_text(
            json.dumps(bench_payload, ensure_ascii=False),
            encoding="utf-8",
        )
        with _LOCK:
            bst = _BENCH_JOBS[dataset_id]
            bst.status = "completed"
            bst.elapsed_sec = total_elapsed
    except Exception as exc:
        with _LOCK:
            bst = _BENCH_JOBS[dataset_id]
            bst.status = "error"
            bst.error = str(exc)
            bst.elapsed_sec = round(time.perf_counter() - t0, 2)


def start_scaling_benchmark(
    dataset_id: str,
    epochs: int = 45,
    seed: int = 42,
    blocking: bool = False,
) -> dict[str, Any]:
    """Ejecuta experimento de curva de aprendizaje (25% vs 60% vs 100% muestras)."""
    dataset_id = validate_dataset_id(dataset_id)
    epochs = max(15, min(120, int(epochs)))
    with _LOCK:
        cur = _BENCH_JOBS.get(dataset_id)
        if cur and cur.status == "running":
            return get_benchmark_status(dataset_id)
        _BENCH_JOBS[dataset_id] = BenchmarkJobState(dataset_id=dataset_id, status="running", total_steps=3)

    if blocking:
        _benchmark_worker(dataset_id, epochs, seed)
    else:
        th = threading.Thread(
            target=_benchmark_worker,
            args=(dataset_id, epochs, seed),
            daemon=True,
        )
        th.start()
    return get_benchmark_status(dataset_id)


def get_benchmark_status(dataset_id: str) -> dict[str, Any]:
    dataset_id = validate_dataset_id(dataset_id)
    with _LOCK:
        bst = _BENCH_JOBS.get(dataset_id)
        if bst is not None:
            return {
                "dataset_id": bst.dataset_id,
                "status": bst.status,
                "current_step": bst.current_step,
                "total_steps": bst.total_steps,
                "points": list(bst.points),
                "elapsed_sec": bst.elapsed_sec,
                "error": bst.error,
            }

    bpath = MODELS_DIR / f"{dataset_id}.bench.json"
    if bpath.exists():
        try:
            return json.loads(bpath.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "dataset_id": dataset_id,
        "status": "idle",
        "current_step": 0,
        "total_steps": 3,
        "points": [],
        "elapsed_sec": 0.0,
        "error": None,
    }


def _ensure_loaded_model(dataset_id: str) -> dict[str, Any]:
    dataset_id = validate_dataset_id(dataset_id)
    with _LOCK:
        if dataset_id in _LOADED_MODELS:
            return _LOADED_MODELS[dataset_id]
    ckpt = MODELS_DIR / f"{dataset_id}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Primero entrena el modelo de IA para el dataset '{dataset_id}'.")
    meta = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model = ConditionalFourierGenerator(
        param_dim=int(meta["param_dim"]),
        max_harmonic=int(meta.get("max_harmonic", MAX_HARMONIC)),
    )
    model.load_state_dict(meta["state_dict"])
    model.eval()
    loaded = {"model": model, "meta": meta}
    with _LOCK:
        _LOADED_MODELS[dataset_id] = loaded
    return loaded


def _pil_to_b64_png(pil: Image.Image) -> str:
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _img_tensor_to_b64_png(img_arr_64: np.ndarray) -> str:
    arr_u8 = np.clip(np.round(img_arr_64 * 255.0), 0, 255).astype(np.uint8)
    return _pil_to_b64_png(Image.fromarray(arr_u8))


def _spectrum_bars_from_coeffs(c_re: np.ndarray, c_im: np.ndarray, max_harmonic: int, max_k: int = 16) -> list[dict[str, float | int]]:
    center = max_harmonic
    bars: list[dict[str, float | int]] = []
    for k in range(1, min(max_k, max_harmonic) + 1):
        amp_pos = float(np.hypot(c_re[center + k], c_im[center + k]))
        amp_neg = float(np.hypot(c_re[center - k], c_im[center - k]))
        bars.append({"k": k, "amp": round(amp_pos + amp_neg, 5)})
    return bars


def predict_from_params(
    dataset_id: str,
    raw_params: dict[str, Any],
    latent_noise_std: float = 0.0,
    seed: int = 123,
    latent_vec: list[float] | None = None,
) -> dict[str, Any]:
    """Usa la IA entrenada para sintetizar espectro, 128 puntos, imagen 64×64 y compara vs Fourier."""
    entry = _ensure_loaded_model(dataset_id)
    model: ConditionalFourierGenerator = entry["model"]
    meta = entry["meta"]
    family_id = str(meta["family_id"])
    param_keys: list[str] = list(meta["param_keys"])
    param_mins = np.asarray(meta["param_mins"], dtype=np.float32)
    param_maxs = np.asarray(meta["param_maxs"], dtype=np.float32)

    cleaned = clamp_params(family_id, raw_params)
    vec = np.array([cleaned[k] for k in param_keys], dtype=np.float32)
    span = np.maximum(param_maxs - param_mins, 1e-6)
    x_norm = ((vec - param_mins) / span) * 2.0 - 1.0

    with torch.no_grad():
        xt = torch.from_numpy(x_norm[None, :])
        z = torch.zeros((1, model.latent_dim), dtype=torch.float32)
        if latent_vec is not None and len(latent_vec) > 0:
            for i, val in enumerate(latent_vec[: model.latent_dim]):
                z[0, i] = float(max(-2.5, min(2.5, val)))
        elif latent_noise_std > 1e-4:
            gen = torch.Generator().manual_seed(int(seed))
            z = torch.randn((1, model.latent_dim), generator=gen) * float(latent_noise_std)
        out = model(xt, y_pts=None, latent_z=z)
        ai_pts = np.clip(out["pred_pts"][0].numpy(), -0.98, 0.98)
        ai_img = torch.sigmoid(out["img_logits"][0]).numpy()
        c_re = out["c_re"][0].numpy()
        c_im = out["c_im"][0].numpy()

    gt = evaluate_sample(family_id, cleaned)
    gt_pts = gt["points"]
    gt_img = gt["image_array"]

    pt_err_px = float(np.sqrt(np.sum((ai_pts - gt_pts) ** 2, axis=-1)).mean() * (256.0 * 0.43))
    ai_mask = ai_img > 0.35
    gt_mask = gt_img > 0.25
    inter = float(np.logical_and(ai_mask, gt_mask).sum())
    union = float(np.logical_or(ai_mask, gt_mask).sum())
    iou_pct = (inter / union * 100.0) if union > 0 else 100.0

    return {
        "family_id": family_id,
        "params": cleaned,
        "ai_points": ai_pts.round(4).tolist(),
        "ai_image_b64": _img_tensor_to_b64_png(ai_img),
        "ai_hd_image_b64": _pil_to_b64_png(render_curve_image(ai_pts, size=DEFAULT_EXPORT_IMAGE_SIZE)),
        "ai_spectrum": _spectrum_bars_from_coeffs(c_re, c_im, model.max_harmonic, max_k=16),
        "gt_points": gt_pts.round(4).tolist(),
        "gt_image_b64": _img_tensor_to_b64_png(gt_img),
        "gt_hd_image_b64": _pil_to_b64_png(render_curve_image(gt_pts, size=DEFAULT_EXPORT_IMAGE_SIZE)),
        "gt_spectrum": gt["spectrum"],
        "gt_formula_str": gt["formula_str"],
        "gt_energy_pct": gt["energy_pct"],
        "comparison": {
            "point_error_px_256": round(pt_err_px, 2),
            "image_iou_pct": round(iou_pct, 2),
        },
    }


def predict_params_from_points(dataset_id: str, raw_points: list[list[float]] | np.ndarray) -> dict[str, Any]:
    """Problema inverso: estima parámetros de la fórmula a partir de un trazo/contorno."""
    entry = _ensure_loaded_model(dataset_id)
    model: ConditionalFourierGenerator = entry["model"]
    meta = entry["meta"]
    family_id = str(meta["family_id"])
    param_keys: list[str] = list(meta["param_keys"])
    param_mins = np.asarray(meta["param_mins"], dtype=np.float32)
    param_maxs = np.asarray(meta["param_maxs"], dtype=np.float32)

    sampled = normalize_polyline_points(raw_points).astype(np.float32)
    with torch.no_grad():
        xt = torch.from_numpy(sampled[None, :, :])
        x_norm_pred = model.invert_params(xt)[0].numpy()

    raw_est = param_mins + ((x_norm_pred + 1.0) * 0.5) * (param_maxs - param_mins)
    raw_dict = {k: float(v) for k, v in zip(param_keys, raw_est)}
    est_params = clamp_params(family_id, raw_dict)

    # Evaluar reconstrucción exacta + síntesis neural usando los parámetros estimados
    pred_bundle = predict_from_params(dataset_id, est_params)
    pred_bundle["input_points"] = np.round(sampled, 4).tolist()
    pred_bundle["input_spectrum"] = compute_spectrum_bars(sampled, max_k=16)
    pred_bundle["estimated_params"] = est_params
    return pred_bundle


def predict_params_from_image_bytes(
    dataset_id: str,
    raw_bytes: bytes,
    mode: str = "auto",
    invert: bool = False,
) -> dict[str, Any]:
    """Problema inverso desde imagen PNG/JPG subida por el usuario."""
    sampled = extract_contour_from_image_bytes(raw_bytes, mode=mode, invert=invert)
    return predict_params_from_points(dataset_id, sampled.tolist())


def export_inference_bundle_zip_bytes(dataset_id: str) -> bytes:
    """Empaqueta el checkpoint .pt + model_arch.py + script infer.py autocontenido en un ZIP."""
    entry = _ensure_loaded_model(dataset_id)
    ckpt_path = MODELS_DIR / f"{dataset_id}.pt"
    meta = entry["meta"]
    family_id = str(meta["family_id"])
    param_keys = list(meta["param_keys"])
    example_params = json.dumps(clamp_params(family_id, {}), ensure_ascii=False)

    infer_py = f'''#!/usr/bin/env python3
"""Script autocontenido generado por Fourier AI Lab para inferencia con PyTorch."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from model_arch import ConditionalFourierGenerator


def _render_points_hd(pts: np.ndarray, size: int = 256) -> Image.Image:
    size = max(64, int(size))
    ss = 2 if size >= 256 else 4
    hi = size * ss
    canvas = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(canvas)
    scale = hi * 0.43
    cx = hi * 0.5
    cy = hi * 0.5
    xy = [(float(cx + p[0] * scale), float(cy + p[1] * scale)) for p in pts]
    if len(xy) >= 3:
        draw.polygon(xy, fill=85)
        closed = xy + [xy[0]]
        stroke_w = max(3, int(round(hi * (0.017 if size >= 128 else 0.036))))
        draw.line(closed, fill=255, width=stroke_w, joint="curve")
    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferencia paramétrica Fourier AI Lab")
    parser.add_argument("--params", type=str, default={json.dumps(example_params)}, help="JSON con parámetros")
    parser.add_argument("--out", type=str, default="sintesis_ia.png", help="Ruta imagen PNG de salida")
    parser.add_argument("--size", type=int, default={DEFAULT_EXPORT_IMAGE_SIZE}, help="Resolución HD en px (por defecto {DEFAULT_EXPORT_IMAGE_SIZE})")
    parser.add_argument("--raw-cnn", action="store_true", help="Guarda el mapa espacial directo 64x64 de la CNN")
    args = parser.parse_args()

    meta = torch.load(Path(__file__).with_name("model.pt"), map_location="cpu", weights_only=False)
    model = ConditionalFourierGenerator(
        param_dim=int(meta["param_dim"]),
        max_harmonic=int(meta.get("max_harmonic", {MAX_HARMONIC})),
    )
    model.load_state_dict(meta["state_dict"])
    model.eval()

    user_params = json.loads(args.params)
    keys = list(meta["param_keys"])
    mins = np.asarray(meta["param_mins"], dtype=np.float32)
    maxs = np.asarray(meta["param_maxs"], dtype=np.float32)
    defaults = np.asarray(meta.get("param_defaults", (mins + maxs) * 0.5), dtype=np.float32)
    vec = np.array([float(user_params.get(k, d)) for k, d in zip(keys, defaults)], dtype=np.float32)
    x_norm = ((np.clip(vec, mins, maxs) - mins) / np.maximum(maxs - mins, 1e-6)) * 2.0 - 1.0

    with torch.no_grad():
        out = model(torch.from_numpy(x_norm[None, :]))
        pts = out["pred_pts"][0].numpy()
        img = torch.sigmoid(out["img_logits"][0]).numpy()

    if args.raw_cnn:
        arr_u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        pil_out = Image.fromarray(arr_u8, mode="L")
    else:
        pil_out = _render_points_hd(pts, size=args.size)
    pil_out.save(args.out)
    print(json.dumps({{"family_id": meta["family_id"], "points_shape": list(pts.shape), "image_size": list(pil_out.size), "saved_image": args.out}}))


if __name__ == "__main__":
    main()
'''

    readme_txt = (
        f"Fourier AI Lab — Paquete de Inferencia Exportado ({dataset_id})\n"
        f"Familia base: {family_id}\n"
        f"Parámetros esperados ({len(param_keys)}): {', '.join(param_keys)}\n\n"
        f"Ejemplo de ejecución (render HD {DEFAULT_EXPORT_IMAGE_SIZE}x{DEFAULT_EXPORT_IMAGE_SIZE}):\n"
        f"  python3 infer.py --params '{example_params}' --size {DEFAULT_EXPORT_IMAGE_SIZE} --out salida.png\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(str(ckpt_path), arcname=f"{dataset_id}_bundle/model.pt")
        zf.write(str(MODEL_ARCH_PATH), arcname=f"{dataset_id}_bundle/model_arch.py")
        zf.writestr(f"{dataset_id}_bundle/infer.py", infer_py)
        zf.writestr(f"{dataset_id}_bundle/README.txt", readme_txt)
    return buf.getvalue()
