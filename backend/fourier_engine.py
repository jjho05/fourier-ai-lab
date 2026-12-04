"""Motor matemático paramétrico de Fourier, extractor de contornos y renderizador de muestras."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

NUM_POINTS = 128
IMG_SIZE = 64
DEFAULT_EXPORT_IMAGE_SIZE = 256
ALLOWED_EXPORT_IMAGE_SIZES = (64, 128, 256, 512)
PREVIEW_SIZE = 256
CUSTOM_CONTOURS_DIR = Path(__file__).resolve().parent.parent / "custom_contours"
_CUSTOM_ID_RE = re.compile(r"^custom_\d+$")


def validate_image_size(size: int) -> int:
    val = int(size)
    if val not in ALLOWED_EXPORT_IMAGE_SIZES:
        allowed = ", ".join(str(s) for s in ALLOWED_EXPORT_IMAGE_SIZES)
        raise ValueError(f"Resolución inválida ({val}px). Usa una de: {allowed}.")
    return val


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    symbol: str
    min_val: float
    max_val: float
    step: float
    default: float
    is_int: bool = False
    unit: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "symbol": self.symbol,
            "min": self.min_val,
            "max": self.max_val,
            "step": self.step,
            "default": self.default,
            "is_int": self.is_int,
            "unit": self.unit,
        }


FAMILY_CATALOG: dict[str, dict[str, Any]] = {
    "rosa_polar": {
        "id": "rosa_polar",
        "name": "Rosa Polar Paramétrica",
        "category": "Fórmula Paramétrica",
        "equation_template": "r(θ) = 1 + β·cos(m·θ)  →  z(t) = ∑ cₖ·e^(i·k·t)",
        "description": "Varía el número de pétalos, profundidad modular, anisotropía y orden armónico.",
        "params": [
            ParamSpec("petals", "Pétalos (m)", "m", 2, 8, 1, 5, is_int=True),
            ParamSpec("modulation", "Modulación radial (β)", "β", 0.15, 0.85, 0.01, 0.48),
            ParamSpec("anisotropy", "Anisotropía X/Y (γ)", "γ", 0.65, 1.45, 0.01, 1.00),
            ParamSpec("phase_twist", "Torsión armónica (Δφ)", "Δφ", -1.10, 1.10, 0.02, 0.00, unit="rad"),
            ParamSpec("rotation_deg", "Rotación global (α)", "α", -90, 90, 1, 0, is_int=False, unit="°"),
            ParamSpec("harmonics_m", "Armónicos conservados (M)", "M", 2, 48, 1, 24, is_int=True),
        ],
    },
    "superformula": {
        "id": "superformula",
        "name": "Superfórmula Bioforma (Gielis)",
        "category": "Fórmula Paramétrica",
        "equation_template": "r(θ) = (|cos(mθ/4)|^n₂ + |sin(mθ/4)|^n₂)^(-1/n₁)",
        "description": "Genera estrellas, células, pétalos y engranajes al variar simetría y exponentes.",
        "params": [
            ParamSpec("symmetry", "Simetría radial (m)", "m", 2, 10, 1, 5, is_int=True),
            ParamSpec("n1", "Exponente global (n₁)", "n₁", 0.60, 3.80, 0.05, 1.25),
            ParamSpec("n2", "Agudeza de lóbulos (n₂)", "n₂", 0.60, 4.50, 0.05, 1.85),
            ParamSpec("anisotropy", "Anisotropía X/Y (γ)", "γ", 0.65, 1.40, 0.01, 1.00),
            ParamSpec("rotation_deg", "Rotación global (α)", "α", -90, 90, 1, 0, unit="°"),
            ParamSpec("harmonics_m", "Armónicos conservados (M)", "M", 2, 48, 1, 32, is_int=True),
        ],
    },
    "lissajous": {
        "id": "lissajous",
        "name": "Lissajous en Plano Complejo",
        "category": "Fórmula Paramétrica",
        "equation_template": "z(t) = sin(fₓ·t + δ) + i·γ·sin(fᵧ·t)",
        "description": "Oscilaciones acopladas convertidas a serie de Fourier variando frecuencias y desfase.",
        "params": [
            ParamSpec("freq_x", "Frecuencia X (fₓ)", "fₓ", 1, 5, 1, 2, is_int=True),
            ParamSpec("freq_y", "Frecuencia Y (fᵧ)", "fᵧ", 1, 6, 1, 3, is_int=True),
            ParamSpec("phase_delta", "Desfase (δ)", "δ", 0.15, 2.95, 0.02, 1.05, unit="rad"),
            ParamSpec("anisotropy", "Relación Y/X (γ)", "γ", 0.65, 1.40, 0.01, 1.00),
            ParamSpec("rotation_deg", "Rotación global (α)", "α", -90, 90, 1, 0, unit="°"),
            ParamSpec("harmonics_m", "Armónicos conservados (M)", "M", 2, 48, 1, 32, is_int=True),
        ],
    },
    "contorno_pi": {
        "id": "contorno_pi",
        "name": "Contorno Símbolo π (Fourier Studio)",
        "category": "Contorno FFT Real",
        "equation_template": "z(t) = ∑ cₖ · α(|k|) · exp(i·(k·t + Δφₖ))",
        "description": "Perturba coeficientes FFT reales de una silueta para sintetizar familias derivadas.",
        "params": [
            ParamSpec("harmonics_m", "Armónicos conservados (M)", "M", 2, 56, 1, 28, is_int=True),
            ParamSpec("harm1_gain", "Escala fundamental (α₁)", "α₁", 0.65, 1.40, 0.01, 1.00),
            ParamSpec("harm2_gain", "Deformación 2.º armónico (α₂)", "α₂", 0.20, 2.20, 0.02, 1.00),
            ParamSpec("harm3_gain", "Detalle armónicos 3–6 (α₃)", "α₃", 0.10, 2.20, 0.02, 1.00),
            ParamSpec("phase_twist", "Torsión espectral (Δφ)", "Δφ", -1.10, 1.10, 0.02, 0.00, unit="rad"),
            ParamSpec("anisotropy", "Anisotropía X/Y (γ)", "γ", 0.65, 1.45, 0.01, 1.00),
            ParamSpec("rotation_deg", "Rotación global (α)", "α", -90, 90, 1, 0, unit="°"),
        ],
    },
    "contorno_engranaje": {
        "id": "contorno_engranaje",
        "name": "Contorno Engranaje Técnico",
        "category": "Contorno FFT Real",
        "equation_template": "z(t) = ∑ cₖ · α(|k|) · exp(i·(k·t + Δφₖ))",
        "description": "Pieza mecánica discretizada en 128 muestras FFT con perturbación paramétrica.",
        "params": [
            ParamSpec("harmonics_m", "Armónicos conservados (M)", "M", 2, 56, 1, 36, is_int=True),
            ParamSpec("harm1_gain", "Escala fundamental (α₁)", "α₁", 0.65, 1.40, 0.01, 1.00),
            ParamSpec("harm2_gain", "Excentricidad 2.º arm. (α₂)", "α₂", 0.20, 2.20, 0.02, 1.00),
            ParamSpec("harm3_gain", "Perfilado de dientes (α₃)", "α₃", 0.15, 2.20, 0.02, 1.00),
            ParamSpec("phase_twist", "Torsión espectral (Δφ)", "Δφ", -1.10, 1.10, 0.02, 0.00, unit="rad"),
            ParamSpec("anisotropy", "Anisotropía X/Y (γ)", "γ", 0.65, 1.45, 0.01, 1.00),
            ParamSpec("rotation_deg", "Rotación global (α)", "α", -90, 90, 1, 0, unit="°"),
        ],
    },
}

# Contornos extraídos/dibujados por el usuario (persistidos en disco para sobrevivir reinicios)
CUSTOM_CONTOURS: dict[str, dict[str, Any]] = {}


def _load_persisted_custom_contours() -> None:
    if not CUSTOM_CONTOURS_DIR.exists():
        return
    for jpath in sorted(CUSTOM_CONTOURS_DIR.glob("custom_*.json")):
        cid = jpath.stem
        if not _CUSTOM_ID_RE.match(cid):
            continue
        try:
            payload = json.loads(jpath.read_text(encoding="utf-8"))
            pts = np.asarray(payload["points"], dtype=np.float64)
            if pts.shape != (NUM_POINTS, 2):
                continue
            CUSTOM_CONTOURS[cid] = {
                "name": str(payload.get("name") or f"Contorno {cid}"),
                "z_base": pts[:, 0] + 1j * pts[:, 1],
            }
        except Exception:
            continue


_load_persisted_custom_contours()


def get_family_schema(family_id: str) -> dict[str, Any]:
    if family_id in FAMILY_CATALOG:
        spec = FAMILY_CATALOG[family_id]
        return {
            "id": spec["id"],
            "name": spec["name"],
            "category": spec["category"],
            "equation_template": spec["equation_template"],
            "description": spec["description"],
            "params": [p.to_dict() for p in spec["params"]],
        }
    if family_id in CUSTOM_CONTOURS:
        meta = CUSTOM_CONTOURS[family_id]
        return {
            "id": family_id,
            "name": meta["name"],
            "category": "Imagen Subida (FFT)",
            "equation_template": "z(t) = ∑ cₖ · α(|k|) · exp(i·(k·t + Δφₖ))",
            "description": "Contorno extraído de imagen real y parametrizado en serie compleja de Fourier.",
            "params": [p.to_dict() for p in FAMILY_CATALOG["contorno_pi"]["params"]],
        }
    raise KeyError(f"Familia no encontrada: {family_id}")


def list_families() -> list[dict[str, Any]]:
    items = [get_family_schema(fid) for fid in FAMILY_CATALOG]
    for cid in CUSTOM_CONTOURS:
        items.append(get_family_schema(cid))
    return items


def clamp_params(family_id: str, raw_params: dict[str, Any] | None = None) -> dict[str, float]:
    raw_params = raw_params or {}
    schema = get_family_schema(family_id)
    cleaned: dict[str, float] = {}
    for p in schema["params"]:
        k = p["key"]
        val = raw_params.get(k, p["default"])
        try:
            fval = float(val)
        except (TypeError, ValueError):
            fval = float(p["default"])
        if not math.isfinite(fval):
            fval = float(p["default"])
        fval = max(float(p["min"]), min(float(p["max"]), fval))
        if p["is_int"]:
            fval = float(int(round(fval)))
        else:
            fval = round(fval, 4)
        cleaned[k] = fval
    return cleaned


def _resample_closed_polyline(pts: np.ndarray, target_n: int = NUM_POINTS) -> np.ndarray:
    """Remuestrea un contorno cerrado por longitud de arco uniforme y lo centra normalizado."""
    if len(pts) < 3:
        theta = np.linspace(0, 2 * np.pi, target_n, endpoint=False)
        return np.stack([0.65 * np.cos(theta), 0.65 * np.sin(theta)], axis=-1).astype(np.float64)

    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-8:
        theta = np.linspace(0, 2 * np.pi, target_n, endpoint=False)
        return np.stack([0.65 * np.cos(theta), 0.65 * np.sin(theta)], axis=-1).astype(np.float64)

    targets = np.linspace(0.0, total, target_n, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    out = np.stack([xs, ys], axis=-1)
    out -= out.mean(axis=0, keepdims=True)
    max_r = float(np.max(np.hypot(out[:, 0], out[:, 1])))
    if max_r > 1e-8:
        out = out * (0.64 / max_r)
    return out.astype(np.float64)


def _preset_pi_points() -> np.ndarray:
    poly = np.array(
        [
            [-0.78, -0.52], [-0.52, -0.66], [0.76, -0.66], [0.80, -0.44], [0.46, -0.44],
            [0.36, 0.24], [0.44, 0.44], [0.64, 0.44], [0.70, 0.60], [0.44, 0.70],
            [0.18, 0.56], [0.18, -0.44], [-0.18, -0.44], [-0.24, 0.34], [-0.42, 0.68],
            [-0.66, 0.62], [-0.48, 0.28], [-0.42, -0.44], [-0.66, -0.44], [-0.80, -0.32],
        ],
        dtype=np.float64,
    )
    return _resample_closed_polyline(poly, NUM_POINTS)


def _preset_gear_points(teeth: int = 8) -> np.ndarray:
    pts: list[list[float]] = []
    steps = teeth * 8
    for i in range(steps):
        ang = (2.0 * np.pi * i) / steps
        sector = (i % 8) / 8.0
        r = 0.72 if 0.18 <= sector <= 0.54 else 0.50
        pts.append([r * math.cos(ang), r * math.sin(ang)])
    return _resample_closed_polyline(np.asarray(pts, dtype=np.float64), NUM_POINTS)


BASE_PI_Z = _preset_pi_points()[:, 0] + 1j * _preset_pi_points()[:, 1]
BASE_GEAR_Z = _preset_gear_points()[:, 0] + 1j * _preset_gear_points()[:, 1]


def _contours_from_gray(gray: np.ndarray, mode: str = "auto", invert: bool = False) -> tuple[list[np.ndarray], np.ndarray]:
    """Genera máscara binaria con Otsu o umbral adaptativo para fotos reales con iluminación desigual."""
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_bright = float(np.median(border_vals)) > 127.0
    if invert:
        bg_bright = not bg_bright

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh_mode = cv2.THRESH_BINARY_INV if bg_bright else cv2.THRESH_BINARY
    _, otsu_mask = cv2.threshold(blur, 0, 255, thresh_mode | cv2.THRESH_OTSU)

    if mode != "adaptive":
        contours, _ = cv2.findContours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        img_area = float(gray.shape[0] * gray.shape[1])
        if contours and mode == "otsu":
            return contours, otsu_mask
        if contours:
            best_area = max(cv2.contourArea(c) for c in contours)
            if 0.005 * img_area <= best_area <= 0.92 * img_area:
                return contours, otsu_mask

    # Fallback adaptativo + cierre morfológico para fotografías con sombras desiguales
    block_sz = max(15, (min(gray.shape[0], gray.shape[1]) // 10) | 1)
    adp = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresh_mode,
        block_sz,
        6,
    )
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(adp, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        contours, _ = cv2.findContours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return contours, closed


def extract_contour_from_image_bytes(
    raw_bytes: bytes,
    mode: str = "auto",
    invert: bool = False,
) -> np.ndarray:
    """Extrae y normaliza el contorno externo principal (128x2) desde PNG/JPG."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("No se pudo decodificar la imagen subida (usa PNG o JPG válido).")

    contours: list[np.ndarray] = []
    mask: np.ndarray | None = None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        if int(alpha.min()) < 245 and int(alpha.max()) > 20:
            mask = (alpha > 120).astype(np.uint8) * 255
            if invert:
                mask = 255 - mask
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    if mask is None:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        contours, mask = _contours_from_gray(gray, mode=mode, invert=invert)

    if not contours and mask is not None:
        edges = cv2.Canny(mask, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No se detectó ningún contorno definido en la imagen.")

    main = max(contours, key=cv2.contourArea)
    if len(main) < 12:
        raise ValueError("El contorno detectado tiene muy pocos puntos; prueba otra figura.")

    poly = main.reshape(-1, 2).astype(np.float64)
    return _resample_closed_polyline(poly, NUM_POINTS)


def normalize_polyline_points(raw_points: list[list[float]] | np.ndarray) -> np.ndarray:
    """Normaliza un trazo dibujado a mano (lista [x, y]) a 128 muestras cerradas."""
    arr = np.asarray(raw_points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 6:
        raise ValueError("Dibuja un trazo continuo con al menos 6 puntos.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("El trazo contiene coordenadas inválidas.")
    span_x = float(np.ptp(arr[:, 0]))
    span_y = float(np.ptp(arr[:, 1]))
    diffs = np.diff(arr, axis=0)
    arc_len = float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())
    if max(span_x, span_y) < 1e-3 or arc_len < 1e-3:
        raise ValueError("El trazo no tiene suficiente recorrido; dibuja una figura cerrada más amplia.")
    return _resample_closed_polyline(arr, NUM_POINTS)


def _persist_and_register_contour(sampled: np.ndarray, label: str) -> dict[str, Any]:
    nums = [int(k.split("_")[1]) for k in CUSTOM_CONTOURS if _CUSTOM_ID_RE.match(k)]
    next_idx = (max(nums) + 1) if nums else 1
    cid = f"custom_{next_idx}"
    clean_label = (label or "Figura personalizada").strip()[:42]
    full_name = f"Contorno: {clean_label}"

    CUSTOM_CONTOURS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": cid,
        "name": full_name,
        "points": np.round(sampled, 6).tolist(),
    }
    (CUSTOM_CONTOURS_DIR / f"{cid}.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    CUSTOM_CONTOURS[cid] = {
        "name": full_name,
        "z_base": sampled[:, 0] + 1j * sampled[:, 1],
    }
    return {"family_id": cid, "schema": get_family_schema(cid)}


def register_contour_from_image_bytes(
    raw_bytes: bytes,
    label: str = "Imagen Subida",
    mode: str = "auto",
    invert: bool = False,
) -> dict[str, Any]:
    """Extrae el contorno externo de una imagen PNG/JPG, lo registra y persiste en disco."""
    sampled = extract_contour_from_image_bytes(raw_bytes, mode=mode, invert=invert)
    return _persist_and_register_contour(sampled, label)


def register_contour_from_points(raw_points: list[list[float]] | np.ndarray, label: str = "Trazo a Mano") -> dict[str, Any]:
    """Convierte un dibujo libre [x, y] del usuario en contorno FFT persistente."""
    sampled = normalize_polyline_points(raw_points)
    return _persist_and_register_contour(sampled, label)


def delete_custom_contour(family_id: str) -> bool:
    """Elimina un contorno personalizado registrado en memoria y disco."""
    if not _CUSTOM_ID_RE.match(family_id):
        raise ValueError("ID de contorno personalizado inválido.")
    CUSTOM_CONTOURS.pop(family_id, None)
    path = CUSTOM_CONTOURS_DIR / f"{family_id}.json"
    if path.exists():
        path.unlink()
        return True
    return False


def ensure_custom_contour_registered(family_id: str, name: str, points: list[list[float]]) -> None:
    """Restaura en memoria un contorno personalizado embebido en un dataset existente."""
    if not _CUSTOM_ID_RE.match(family_id) or family_id in CUSTOM_CONTOURS:
        return
    arr = np.asarray(points, dtype=np.float64)
    if arr.shape != (NUM_POINTS, 2):
        return
    CUSTOM_CONTOURS[family_id] = {
        "name": name or f"Contorno {family_id}",
        "z_base": arr[:, 0] + 1j * arr[:, 1],
    }


def _spectral_transform_contour(z_base: np.ndarray, params: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """Perturba el espectro FFT complejo c_k y reconstruye la curva continua evaluada en N muestras."""
    n = len(z_base)
    c_raw = np.fft.fft(z_base) / n
    freqs = np.fft.fftfreq(n, d=1.0 / n)  # enteros -n/2 .. n/2 - 1

    m_cut = int(round(params.get("harmonics_m", 28)))
    g1 = float(params.get("harm1_gain", 1.0))
    g2 = float(params.get("harm2_gain", 1.0))
    g3 = float(params.get("harm3_gain", 1.0))
    twist = float(params.get("phase_twist", 0.0))
    aniso = float(params.get("anisotropy", 1.0))
    rot_rad = math.radians(float(params.get("rotation_deg", 0.0)))

    c_mod = np.zeros_like(c_raw)
    total_energy = 0.0
    kept_energy = 0.0

    for idx, k in enumerate(freqs):
        c_val = c_raw[idx]
        ak = abs(float(k))
        if ak == 1:
            c_val = c_val * g1
        elif ak == 2:
            c_val = c_val * g2
        elif 3 <= ak <= 6:
            c_val = c_val * g3

        if ak > 0:
            sign_k = 1.0 if k > 0 else -1.0
            phi_shift = sign_k * twist * min(ak, 4.0) / 2.0 + rot_rad
            c_val = c_val * np.exp(1j * phi_shift)

        e_k = float(abs(c_val) ** 2)
        if ak > 0:
            total_energy += e_k
        if ak <= m_cut:
            c_mod[idx] = c_val
            if ak > 0:
                kept_energy += e_k

    z_syn = np.fft.ifft(c_mod * n)
    # Aplicar anisotropía espacial manteniendo centro en el origen
    z_syn = z_syn - np.mean(z_syn)
    pts = np.stack([z_syn.real * aniso, z_syn.imag / math.sqrt(max(0.5, aniso))], axis=-1)

    # Normalización acotada suave para preservar deformación visual sin salirse del cuadro [-0.92, 0.92]
    max_coord = float(np.max(np.abs(pts)))
    if max_coord > 0.88:
        pts = pts * (0.88 / max_coord)

    # Recalcular FFT final limpio sobre pts ya transformados (fórmula fiel a la imagen guardada)
    z_final = pts[:, 0] + 1j * pts[:, 1]
    c_final = np.fft.fft(z_final) / n
    energy_pct = (kept_energy / total_energy * 100.0) if total_energy > 1e-12 else 100.0
    return pts.astype(np.float32), c_final, float(min(100.0, energy_pct))


def _parametric_to_fourier(family_id: str, params: dict[str, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """Evalúa una curva paramétrica analítica y aplica truncamiento armónico de Fourier."""
    n = NUM_POINTS
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    aniso = float(params.get("anisotropy", 1.0))
    rot_rad = math.radians(float(params.get("rotation_deg", 0.0)))
    twist = float(params.get("phase_twist", 0.0))
    m_cut = int(round(params.get("harmonics_m", 28)))

    if family_id == "rosa_polar":
        m = int(round(params["petals"]))
        beta = float(params["modulation"])
        r = 1.0 + beta * np.cos(m * t)
        x = r * np.cos(t)
        y = r * np.sin(t)
    elif family_id == "superformula":
        m = float(params["symmetry"])
        n1 = float(params["n1"])
        n2 = float(params["n2"])
        half = (m * t) / 4.0
        term = np.abs(np.cos(half)) ** n2 + np.abs(np.sin(half)) ** n2
        r = np.power(np.maximum(term, 1e-6), -1.0 / n1)
        x = r * np.cos(t)
        y = r * np.sin(t)
    elif family_id == "lissajous":
        fx = float(params["freq_x"])
        fy = float(params["freq_y"])
        delta = float(params["phase_delta"])
        x = np.sin(fx * t + delta)
        y = np.sin(fy * t)
    else:
        raise KeyError(f"Familia paramétrica desconocida: {family_id}")

    pts0 = np.stack([x, y], axis=-1)
    pts0 -= pts0.mean(axis=0, keepdims=True)
    peak = float(np.max(np.hypot(pts0[:, 0], pts0[:, 1])))
    if peak > 1e-8:
        pts0 = pts0 * (0.64 / peak)

    # Pasar por DFT/FFT real con corte de armónicos M + torsión de fase
    z0 = pts0[:, 0] + 1j * pts0[:, 1]
    c_raw = np.fft.fft(z0) / n
    freqs = np.fft.fftfreq(n, d=1.0 / n)

    c_kept = np.zeros_like(c_raw)
    total_energy = 0.0
    kept_energy = 0.0
    for idx, k in enumerate(freqs):
        c_val = c_raw[idx]
        ak = abs(float(k))
        if ak > 0:
            sign_k = 1.0 if k > 0 else -1.0
            c_val = c_val * np.exp(1j * (sign_k * twist * min(ak, 4.0) / 2.0 + rot_rad))
            total_energy += float(abs(c_val) ** 2)
        if ak <= m_cut:
            c_kept[idx] = c_val
            if ak > 0:
                kept_energy += float(abs(c_val) ** 2)

    z_rec = np.fft.ifft(c_kept * n)
    pts = np.stack([z_rec.real * aniso, z_rec.imag / math.sqrt(max(0.5, aniso))], axis=-1)
    max_coord = float(np.max(np.abs(pts)))
    if max_coord > 0.88:
        pts = pts * (0.88 / max_coord)

    z_final = pts[:, 0] + 1j * pts[:, 1]
    c_final = np.fft.fft(z_final) / n
    energy_pct = (kept_energy / total_energy * 100.0) if total_energy > 1e-12 else 100.0
    return pts.astype(np.float32), c_final, float(min(100.0, energy_pct))


def _format_live_formula(c_final: np.ndarray, m_cut: int) -> tuple[str, list[dict[str, float | int]]]:
    n = len(c_final)
    freqs = np.fft.fftfreq(n, d=1.0 / n)
    terms: list[dict[str, float | int]] = []
    for idx, k in enumerate(freqs):
        c_val = c_final[idx]
        amp = float(abs(c_val))
        if int(round(k)) == 0 or amp < 1e-4 or abs(int(round(k))) > m_cut:
            continue
        terms.append(
            {
                "k": int(round(k)),
                "re": round(float(c_val.real), 5),
                "im": round(float(c_val.imag), 5),
                "amp": round(amp, 5),
                "phase": round(float(np.angle(c_val)), 4),
            }
        )
    terms.sort(key=lambda item: float(item["amp"]), reverse=True)
    top = terms[:4]
    parts = [f"{item['amp']:.3f}·e^(i·({item['k']}t{'+' if float(item['phase']) >= 0 else ''}{item['phase']:.2f}))" for item in top]
    formula_str = f"z(t) ≈ {' + '.join(parts)}  [M={m_cut}]" if parts else f"z(t) ≈ 0  [M={m_cut}]"
    return formula_str, terms


def render_curve_image(pts: np.ndarray, size: int = IMG_SIZE) -> Image.Image:
    """Renderiza el contorno cerrado y suave como imagen PNG (64px CNN o HD 128–512px) con LANCZOS."""
    size = max(32, int(size))
    ss = 2 if size >= 256 else (3 if size >= 128 else 4)
    hi = size * ss
    canvas = Image.new("L", (hi, hi), 0)
    draw = ImageDraw.Draw(canvas)

    # Mapear [-1, 1] -> margen del 10 % en el lienzo
    scale = hi * 0.43
    cx = hi * 0.5
    cy = hi * 0.5
    xy = [(float(cx + p[0] * scale), float(cy + p[1] * scale)) for p in pts]
    if len(xy) >= 3:
        draw.polygon(xy, fill=85)
        closed_xy = xy + [xy[0]]
        stroke_ratio = 0.017 if size >= 128 else 0.036
        stroke_w = max(3, int(round(hi * stroke_ratio)))
        draw.line(closed_xy, fill=255, width=stroke_w, joint="curve")

    return canvas.resize((size, size), Image.Resampling.LANCZOS)


def compute_spectrum_bars(pts: np.ndarray, max_k: int = 16) -> list[dict[str, float | int]]:
    """Calcula la energía armónica total (|c_{+k}| + |c_{-k}|) para graficar el espectro k=1..max_k."""
    z = pts[:, 0].astype(np.float64) + 1j * pts[:, 1].astype(np.float64)
    n = len(z)
    c = np.fft.fft(z) / n
    bars: list[dict[str, float | int]] = []
    for k in range(1, max_k + 1):
        amp = float(abs(c[k]) + abs(c[n - k]))
        bars.append({"k": k, "amp": round(amp, 5)})
    return bars


def evaluate_sample(
    family_id: str,
    raw_params: dict[str, Any] | None = None,
    hd_size: int | None = None,
) -> dict[str, Any]:
    """Evalúa una combinación de parámetros y devuelve puntos, fórmula, energía e imágenes."""
    params = clamp_params(family_id, raw_params)

    if family_id == "contorno_pi":
        pts, c_final, energy_pct = _spectral_transform_contour(BASE_PI_Z, params)
    elif family_id == "contorno_engranaje":
        pts, c_final, energy_pct = _spectral_transform_contour(BASE_GEAR_Z, params)
    elif family_id in CUSTOM_CONTOURS:
        pts, c_final, energy_pct = _spectral_transform_contour(CUSTOM_CONTOURS[family_id]["z_base"], params)
    else:
        pts, c_final, energy_pct = _parametric_to_fourier(family_id, params)

    m_cut = int(round(params.get("harmonics_m", 28)))
    formula_str, epicycles = _format_live_formula(c_final, m_cut)
    img_64 = render_curve_image(pts, size=IMG_SIZE)
    img_array = np.asarray(img_64, dtype=np.float32) / 255.0
    img_hd = img_64 if hd_size == IMG_SIZE else (render_curve_image(pts, size=hd_size) if hd_size else None)

    out: dict[str, Any] = {
        "family_id": family_id,
        "params": params,
        "points": pts,  # (128, 2) float32
        "epicycles": epicycles[:28],
        "spectrum": compute_spectrum_bars(pts, max_k=16),
        "formula_str": formula_str,
        "energy_pct": round(energy_pct, 2),
        "image_64": img_64,
        "image_array": img_array,
    }
    if img_hd is not None:
        out["image_hd"] = img_hd
    return out
