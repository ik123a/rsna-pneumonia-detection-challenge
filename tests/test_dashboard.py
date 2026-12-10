import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image

import app as dashboard


class DashboardSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        transport = httpx.ASGITransport(app=dashboard.app)
        self.client = httpx.AsyncClient(transport=transport, base_url="http://test.local")
        self.addAsyncCleanup(self.client.aclose)
        data = io.BytesIO()
        Image.new("RGB", (9, 7), color=(21, 69, 99)).save(data, format="PNG")
        self.png = data.getvalue()

    async def test_dashboard_and_health_are_available_without_weights(self):
        html = await self.client.get("/", follow_redirects=True)
        self.assertEqual(html.status_code, 200)
        self.assertIn("text/html", html.headers["content-type"])
        health = await self.client.get("/api/health")
        self.assertEqual(health.json()["status"], "ok")

    async def test_empty_and_invalid_uploads_report_client_errors(self):
        for filename, payload in (("fixture.png", b""), ("fixture.png", b"not an image"), ("fixture.dcm", b"not DICOM")):
            with self.subTest(payload=payload), patch.object(dashboard, "get_inference_model") as model:
                resp = await self.client.post("/api/predict", files={"file": (filename, payload, "application/octet-stream")})
                self.assertEqual(resp.status_code, 400)
                self.assertFalse(resp.json()["success"])
                model.assert_not_called()

    async def test_missing_checkpoint_does_not_initialize_or_download_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            dashboard.config, "MODEL_SAVE_PATH", str(Path(tmp) / "not-present.pth")
        ), patch.object(dashboard, "_loaded_model", None), patch.object(dashboard.detection_model, "get_model") as model:
            resp = await self.client.post("/api/predict", files={"file": ("fixture.png", self.png, "image/png")})
            self.assertEqual(resp.status_code, 503)
            self.assertIn("trained RSNA checkpoint", resp.json()["error"])
            model.assert_not_called()

    async def test_synthetic_png_passes_through_to_model_stub(self):
        with patch.object(dashboard, "get_inference_model", return_value=(object(), "cpu")), patch.object(
            dashboard, "run_model_inference", return_value=[]
        ) as infer:
            resp = await self.client.post("/api/predict", files={"file": ("fixture.png", self.png, "image/png")})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertEqual((data["width"], data["height"], data["predictions"]), (9, 7, []))
        self.assertTrue(data["image"].startswith("data:image/png;base64,"))
        self.assertEqual(infer.call_args.args[2][0, 0].tolist(), [21, 69, 99])

    async def test_checkpoint_restore_does_not_request_pretrained_weights(self):
        mocked_model = unittest.mock.MagicMock()
        mocked_model.roi_heads.box_predictor.cls_score.in_features = 64
        with patch.object(dashboard.detection_model, "fasterrcnn_resnet50_fpn", return_value=mocked_model) as factory:
            dashboard.detection_model.get_model(pretrained=False)
        self.assertIsNone(factory.call_args.kwargs["weights"])
        self.assertIsNone(factory.call_args.kwargs["weights_backbone"])
