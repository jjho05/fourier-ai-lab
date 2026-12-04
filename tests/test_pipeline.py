"""Pruebas de integración del motor Fourier, generación de datasets, PyTorch y API REST."""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ai_trainer import (  # noqa: E402
    MODELS_DIR,
    _BENCH_JOBS,
    _JOBS,
    _LOADED_MODELS,
    clear_dataset_model_state,
    export_inference_bundle_zip_bytes,
    get_benchmark_status,
    get_training_status,
    predict_from_params,
    predict_params_from_points,
    start_scaling_benchmark,
    start_training,
)
from backend.dataset_builder import (  # noqa: E402
    DATASETS_DIR,
    append_manual_sample,
    export_dataset_zip_bytes,
    generate_parametric_dataset,
    get_dataset_details,
    get_sample_image_path,
    load_dataset_tensors,
    validate_dataset_id,
)
from backend.fourier_engine import (  # noqa: E402
    CUSTOM_CONTOURS,
    CUSTOM_CONTOURS_DIR,
    IMG_SIZE,
    NUM_POINTS,
    _load_persisted_custom_contours,
    delete_custom_contour,
    evaluate_sample,
    list_families,
    normalize_polyline_points,
    register_contour_from_image_bytes,
    validate_image_size,
)
from backend.server import app  # noqa: E402


def _cleanup_dataset(dataset_id: str) -> None:
    shutil.rmtree(DATASETS_DIR / dataset_id, ignore_errors=True)
    clear_dataset_model_state(dataset_id)


class FourierAILabPipelineTests(unittest.TestCase):
    def test_parametric_families_evaluate_shapes_and_energy(self) -> None:
        families = list_families()
        fam_ids = {f["id"] for f in families}
        self.assertTrue({"rosa_polar", "superformula", "lissajous", "contorno_pi", "contorno_engranaje"}.issubset(fam_ids))

        res_low = evaluate_sample("rosa_polar", {"petals": 5, "modulation": 0.45, "harmonics_m": 4})
        res_high = evaluate_sample("rosa_polar", {"petals": 5, "modulation": 0.45, "harmonics_m": 40}, hd_size=256)
        self.assertEqual(res_low["points"].shape, (NUM_POINTS, 2))
        self.assertEqual(res_low["image_array"].shape, (IMG_SIZE, IMG_SIZE))
        self.assertEqual(res_high["image_hd"].size, (256, 256))
        self.assertLessEqual(res_low["energy_pct"], res_high["energy_pct"])
        self.assertGreater(res_high["energy_pct"], 95.0)
        self.assertIn("e^(i·", res_high["formula_str"])
        self.assertLess(float(np.abs(res_high["points"]).max()), 1.0)

    def test_upload_image_contour_persistence_and_perturbation(self) -> None:
        img = Image.new("RGB", (128, 128), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.polygon([(64, 14), (114, 64), (64, 114), (14, 64)], fill=(20, 20, 20))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        before_keys = set(CUSTOM_CONTOURS.keys())
        reg = register_contour_from_image_bytes(buf.getvalue(), label="RomboTest")
        cid = reg["family_id"]
        self.addCleanup(lambda: [delete_custom_contour(k) for k in set(CUSTOM_CONTOURS.keys()) - before_keys])

        self.assertTrue(cid.startswith("custom_"))
        self.assertTrue((CUSTOM_CONTOURS_DIR / f"{cid}.json").exists())

        # Simular reinicio de servidor recargando desde disco
        CUSTOM_CONTOURS.pop(cid, None)
        _load_persisted_custom_contours()
        self.assertIn(cid, CUSTOM_CONTOURS)

        ev = evaluate_sample(cid, {"harm2_gain": 1.6, "rotation_deg": 35, "anisotropy": 1.2})
        self.assertEqual(ev["points"].shape, (NUM_POINTS, 2))
        self.assertEqual(len(ev["spectrum"]), 16)
        self.assertGreater(float(ev["image_array"].max()), 0.5)

        # Foto simulada con sombreado desigual: modo adaptativo recupera contorno sin romper
        grad_x = np.linspace(130, 245, 128, dtype=np.uint8)[None, :]
        shaded_bg = np.repeat(grad_x, 128, axis=0)
        shaded_img = Image.fromarray(shaded_bg)
        s_draw = ImageDraw.Draw(shaded_img)
        s_draw.ellipse([(30, 28), (98, 100)], fill=28)
        s_buf = io.BytesIO()
        shaded_img.save(s_buf, format="PNG")
        reg_adp = register_contour_from_image_bytes(s_buf.getvalue(), label="FotoSombra", mode="adaptive", invert=False)
        self.assertTrue(reg_adp["family_id"].startswith("custom_"))

    def test_dataset_generation_append_and_zip_export(self) -> None:
        with self.assertRaises(ValueError):
            validate_image_size(999)

        ds_id = "_test_ds_super"
        self.addCleanup(_cleanup_dataset, ds_id)

        created = generate_parametric_dataset("superformula", count=24, dataset_id=ds_id, seed=123)
        self.assertEqual(created["manifest"]["count"], 24)

        ds_dir = DATASETS_DIR / ds_id
        self.assertTrue((ds_dir / "manifest.json").exists())
        self.assertTrue((ds_dir / "metadata.csv").exists())
        self.assertTrue((ds_dir / "dataset.jsonl").exists())
        self.assertTrue((ds_dir / "tensors.npz").exists())

        appended = append_manual_sample(
            ds_id,
            "superformula",
            {"symmetry": 7, "n1": 1.8, "n2": 2.4, "anisotropy": 1.15},
        )
        self.assertEqual(appended["manifest"]["count"], 25)

        bundle = load_dataset_tensors(ds_id)
        self.assertEqual(bundle["X_params"].shape[0], 25)
        self.assertEqual(bundle["Y_points"].shape, (25, NUM_POINTS, 2))
        self.assertEqual(bundle["Y_images"].shape, (25, IMG_SIZE, IMG_SIZE))

        with (ds_dir / "metadata.csv").open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 25)

        jsonl_lines = [json.loads(line) for line in (ds_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(jsonl_lines), 25)
        details = get_dataset_details(ds_id, limit=5, offset=0)
        self.assertEqual(details["total"], 25)
        self.assertEqual(len(details["samples"]), 5)

        img_path = get_sample_image_path(ds_id, "sample_0025.png")
        self.assertTrue(img_path.exists())
        with Image.open(img_path) as sample_im:
            self.assertEqual(sample_im.size, (256, 256))

        zip_bytes = export_dataset_zip_bytes(ds_id)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = set(zf.namelist())
        self.assertIn(f"{ds_id}/metadata.csv", names)
        self.assertIn(f"{ds_id}/tensors.npz", names)
        self.assertIn(f"{ds_id}/images/sample_0025.png", names)

    def test_pytorch_training_and_unseen_synthesis(self) -> None:
        ds_id = "_test_train_rosa"
        self.addCleanup(_cleanup_dataset, ds_id)

        generate_parametric_dataset("rosa_polar", count=70, dataset_id=ds_id, seed=2026)
        raw_petals = [int(round(r[0])) for r in load_dataset_tensors(ds_id)["raw_params"]]
        for edge_val in (2, 8):
            self.assertGreaterEqual(raw_petals.count(edge_val), 8)

        status = start_training(ds_id, epochs=30, batch_size=24, lr=3e-3, seed=7, blocking=True)

        self.assertEqual(status["status"], "completed")
        self.assertTrue(status["model_ready"])
        self.assertTrue((MODELS_DIR / f"{ds_id}.pt").exists())

        history = status["history"]
        self.assertEqual(len(history), 30)
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertIn("best_epoch", status["metrics"])
        self.assertEqual(status["metrics"]["final_val_loss"], min(r["val_loss"] for r in history))

        unseen = {
            "petals": 6,
            "modulation": 0.62,
            "anisotropy": 1.18,
            "phase_twist": 0.35,
            "rotation_deg": 22,
            "harmonics_m": 28,
        }
        pred = predict_from_params(ds_id, unseen)
        self.assertEqual(len(pred["ai_points"]), NUM_POINTS)
        self.assertEqual(len(pred["gt_points"]), NUM_POINTS)
        self.assertEqual(len(pred["ai_spectrum"]), 16)
        self.assertEqual(len(pred["gt_spectrum"]), 16)
        self.assertTrue(pred["ai_image_b64"].startswith("data:image/png;base64,"))
        self.assertTrue(pred["gt_image_b64"].startswith("data:image/png;base64,"))
        self.assertTrue(pred["ai_hd_image_b64"].startswith("data:image/png;base64,"))
        self.assertTrue(pred["gt_hd_image_b64"].startswith("data:image/png;base64,"))
        self.assertGreater(pred["comparison"]["image_iou_pct"], 25.0)
        self.assertLess(pred["comparison"]["point_error_px_256"], 35.0)

        # Problema inverso: trazo desplazado -> estimación de parámetros
        gt_curve = evaluate_sample("rosa_polar", unseen)["points"]
        rolled = np.roll(gt_curve, 29, axis=0) * 0.75
        inv = predict_params_from_points(ds_id, rolled.tolist())
        self.assertIn("petals", inv["estimated_params"])
        self.assertTrue(inv["ai_image_b64"].startswith("data:image/png;base64,"))

        # Problema inverso vía HTTP /api/invert-image con PNG
        inv_png_buf = io.BytesIO()
        evaluate_sample("rosa_polar", unseen)["image_64"].save(inv_png_buf, format="PNG")
        inv_http = TestClient(app).post(
            "/api/invert-image",
            data={"dataset_id": ds_id, "mode": "auto", "invert": "false"},
            files={"file": ("rosa.png", inv_png_buf.getvalue(), "image/png")},
        )
        self.assertEqual(inv_http.status_code, 200)
        self.assertIn("petals", inv_http.json()["estimated_params"])

        # Benchmark de escalamiento de datos
        bench = start_scaling_benchmark(ds_id, epochs=15, seed=7, blocking=True)
        self.assertEqual(bench["status"], "completed")
        self.assertEqual(len(bench["points"]), 3)
        sizes = [p["train_samples"] for p in bench["points"]]
        self.assertEqual(sizes, sorted(sizes))

        # Verificar persistencia en disco tras limpiar cachés en memoria (_JOBS / _BENCH_JOBS)
        _JOBS.pop(ds_id, None)
        _BENCH_JOBS.pop(ds_id, None)
        _LOADED_MODELS.pop(ds_id, None)
        persisted_train = get_training_status(ds_id)
        self.assertEqual(persisted_train["status"], "completed")
        self.assertGreaterEqual(len(persisted_train["history"]), 1)
        persisted_bench = get_benchmark_status(ds_id)
        self.assertEqual(persisted_bench["status"], "completed")
        self.assertEqual(len(persisted_bench["points"]), 3)
        self.assertTrue((MODELS_DIR / f"{ds_id}.bench.json").exists())

        # Exportar script PyTorch autocontenido y ejecutarlo fuera de la app
        bundle_bytes = export_inference_bundle_zip_bytes(ds_id)
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(io.BytesIO(bundle_bytes), "r") as zf:
                zf.extractall(tmpdir)
            bdir = Path(tmpdir) / f"{ds_id}_bundle"
            self.assertTrue((bdir / "infer.py").exists())
            out_png = bdir / "salida.png"
            proc = subprocess.run(
                [sys.executable, "infer.py", "--out", str(out_png)],
                cwd=str(bdir),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("points_shape", proc.stdout)
            with Image.open(out_png) as gen_img:
                self.assertEqual(gen_img.size, (256, 256))
            raw_png = bdir / "raw.png"
            subprocess.run(
                [sys.executable, "infer.py", "--raw-cnn", "--out", str(raw_png)],
                cwd=str(bdir),
                capture_output=True,
                text=True,
                check=True,
            )
            with Image.open(raw_png) as raw_img:
                self.assertEqual(raw_img.size, (IMG_SIZE, IMG_SIZE))

        # La perturbación latente (aleatoria y 2D explícita) produce variación controlada
        pred_var = predict_from_params(ds_id, unseen, latent_noise_std=0.65, seed=99)
        self.assertNotEqual(pred["ai_points"], pred_var["ai_points"])
        pred_2d = predict_from_params(ds_id, unseen, latent_vec=[1.5, -1.2])
        self.assertNotEqual(pred["ai_points"], pred_2d["ai_points"])

    def test_fastapi_endpoints_and_validation(self) -> None:
        client = TestClient(app)

        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Fourier AI Lab", home.text)

        fams = client.get("/api/families")
        self.assertEqual(fams.status_code, 200)
        self.assertGreaterEqual(len(fams.json()["families"]), 5)

        prev = client.post("/api/preview", json={"family_id": "lissajous", "params": {"freq_x": 3, "freq_y": 4}})
        self.assertEqual(prev.status_code, 200)
        self.assertTrue(prev.json()["image_b64"].startswith("data:image/png;base64,"))
        self.assertTrue(prev.json()["hd_image_b64"].startswith("data:image/png;base64,"))

        # Validación de ID contra path traversal
        with self.assertRaises(ValueError):
            validate_dataset_id("../etc/passwd")
        bad_ds = client.get("/api/datasets/bad..id")
        self.assertEqual(bad_ds.status_code, 404)

        ds_id = "_test_api_pi"
        self.addCleanup(_cleanup_dataset, ds_id)

        gen = client.post(
            "/api/datasets/generate",
            json={"family_id": "contorno_pi", "count": 20, "dataset_id": ds_id, "seed": 9},
        )
        self.assertEqual(gen.status_code, 200)
        self.assertEqual(gen.json()["manifest"]["count"], 20)

        append_resp = client.post(
            "/api/datasets/append",
            json={"dataset_id": ds_id, "family_id": "contorno_pi", "params": {"harm2_gain": 1.4, "rotation_deg": 18}},
        )
        self.assertEqual(append_resp.status_code, 200)
        self.assertEqual(append_resp.json()["manifest"]["count"], 21)

        train_idle = client.get(f"/api/train/{ds_id}")
        self.assertEqual(train_idle.status_code, 200)
        self.assertEqual(train_idle.json()["status"], "idle")

        # Subida de imagen PNG para extraer contorno vía endpoint HTTP
        up_img = Image.new("RGB", (96, 96), color=(255, 255, 255))
        up_draw = ImageDraw.Draw(up_img)
        up_draw.ellipse([(20, 24), (76, 72)], fill=(15, 15, 15))
        up_buf = io.BytesIO()
        up_img.save(up_buf, format="PNG")
        before_custom = set(CUSTOM_CONTOURS.keys())
        self.addCleanup(lambda: [delete_custom_contour(k) for k in set(CUSTOM_CONTOURS.keys()) - before_custom])
        up_resp = client.post(
            "/api/upload-image",
            files={"file": ("ovalo.png", up_buf.getvalue(), "image/png")},
            data={"label": "OvaloHTTP"},
        )
        self.assertEqual(up_resp.status_code, 200)
        up_cid = up_resp.json()["family_id"]
        self.assertTrue(up_cid.startswith("custom_"))

        # Trazo degenerado de longitud cero debe rechazarse con ValueError / HTTP 400
        with self.assertRaises(ValueError):
            normalize_polyline_points([[10.0, 20.0]] * 8)
        bad_pts_resp = client.post("/api/upload-points", json={"points": [[0.0, 0.0]] * 6, "label": "Degenerado"})
        self.assertEqual(bad_pts_resp.status_code, 400)

        # Un dataset creado con un contorno custom_* conserva su contorno embebido tras borrarlo del catálogo
        theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        pts_circle = np.stack([120 + 60 * np.cos(theta), 120 + 45 * np.sin(theta)], axis=-1).tolist()
        pts_resp = client.post("/api/upload-points", json={"points": pts_circle, "label": "ElipsePad"})
        self.assertEqual(pts_resp.status_code, 200)
        pts_cid = pts_resp.json()["family_id"]

        ds_custom = "_test_api_custom_persist"
        self.addCleanup(_cleanup_dataset, ds_custom)
        self.addCleanup(lambda: delete_custom_contour(pts_cid))
        gen_c = client.post(
            "/api/datasets/generate",
            json={"family_id": pts_cid, "count": 16, "dataset_id": ds_custom, "seed": 5},
        )
        self.assertEqual(gen_c.status_code, 200)

        del_cid = client.delete(f"/api/custom-contours/{pts_cid}")
        self.assertEqual(del_cid.status_code, 200)

        det_custom = client.get(f"/api/datasets/{ds_custom}?limit=6")
        self.assertEqual(det_custom.status_code, 200)
        self.assertEqual(det_custom.json()["manifest"]["family_id"], pts_cid)
        self.assertIn(pts_cid, CUSTOM_CONTOURS)

        det = client.get(f"/api/datasets/{ds_id}?limit=10&offset=0")
        self.assertEqual(det.status_code, 200)
        self.assertEqual(det.json()["total"], 21)
        self.assertEqual(len(det.json()["samples"]), 10)

        insp = client.get(f"/api/datasets/{ds_id}/inspect?limit=8")
        self.assertEqual(insp.status_code, 200)
        self.assertEqual(len(insp.json()["csv_rows"]), 8)
        self.assertEqual(insp.json()["tensors"]["Y_images"]["shape"], [21, IMG_SIZE, IMG_SIZE])

        img_resp = client.get(f"/api/datasets/{ds_id}/images/sample_0001.png")
        self.assertEqual(img_resp.status_code, 200)
        self.assertEqual(img_resp.headers["content-type"], "image/png")

        zip_resp = client.get(f"/api/datasets/{ds_id}/zip")
        self.assertEqual(zip_resp.status_code, 200)
        self.assertEqual(zip_resp.headers["content-type"], "application/zip")

        bench_idle = client.get(f"/api/benchmark/{ds_id}")
        self.assertEqual(bench_idle.status_code, 200)
        self.assertEqual(bench_idle.json()["status"], "idle")

        del_ds = client.delete(f"/api/datasets/{ds_id}")
        self.assertEqual(del_ds.status_code, 200)
        self.assertFalse((DATASETS_DIR / ds_id).exists())
        self.assertFalse((MODELS_DIR / f"{ds_id}.bench.json").exists())


if __name__ == "__main__":
    unittest.main()
