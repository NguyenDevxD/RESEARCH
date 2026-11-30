import os
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from closed_loop.fast_inference import (
    CAXTON_MEAN,
    CAXTON_STD,
    GPUPreprocessor,
    crop_roi,
    fast_inference_step,
    forward_with_masks,
    prepare_model_for_inference,
)


class TinyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, stride=4)
        self.fc = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=(2, 3)))


class TestCrop(unittest.TestCase):
    def setUp(self):
        self.frame = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3).astype(np.uint8)

    def test_inside_is_view(self):
        roi = crop_roi(self.frame, (320, 240), 320)
        self.assertEqual(roi.shape, (320, 320, 3))
        self.assertTrue(np.shares_memory(roi, self.frame))
        np.testing.assert_array_equal(roi, self.frame[80:400, 160:480])

    def test_border_zero_pad_like_pil(self):
        roi = crop_roi(self.frame, (10, 10), 100)
        self.assertEqual(roi.shape, (100, 100, 3))
        self.assertTrue((roi[:40, :, :] == 0).all() and (roi[:, :40, :] == 0).all())
        np.testing.assert_array_equal(roi[40:, 40:], self.frame[:60, :60])

    def test_outside_raises(self):
        with self.assertRaises(ValueError):
            crop_roi(self.frame, (5000, 5000), 100)


class TestPreprocess(unittest.TestCase):
    def test_matches_reference(self):
        rng = np.random.default_rng(0)
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        pre = GPUPreprocessor("cpu", CAXTON_MEAN, CAXTON_STD, crop_size=320)
        x = pre(frame, (300, 200))
        self.assertEqual(tuple(x.shape), (1, 3, 224, 224))
        # reference: manual BGR->RGB, /255, antialiased bilinear resize, normalise
        roi = frame[40:360, 140:460, ::-1].astype(np.float32) / 255.0
        ref = torch.from_numpy(roi.copy()).permute(2, 0, 1).unsqueeze(0)
        ref = F.interpolate(ref, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        ref = (ref - torch.tensor(CAXTON_MEAN).view(1, 3, 1, 1)) / torch.tensor(CAXTON_STD).view(1, 3, 1, 1)
        torch.testing.assert_close(x, ref, atol=1e-5, rtol=1e-5)

    def test_legacy_pil_equivalence(self):
        try:
            from PIL import Image
            from torchvision import transforms
        except Exception:
            self.skipTest("torchvision/PIL not installed")
        rng = np.random.default_rng(1)
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
        import cv2

        legacy = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                     transforms.Normalize(CAXTON_MEAN, CAXTON_STD)])
        crop = cv2.cvtColor(frame[40:360, 140:460], cv2.COLOR_BGR2RGB)
        ref = legacy(Image.fromarray(crop)).unsqueeze(0)
        x = GPUPreprocessor("cpu", crop_size=320)(frame, (300, 200))
        # PIL rounds to uint8 after resizing -> tiny differences only
        self.assertLess((x - ref).abs().mean().item(), 0.02)


class TestFastStep(unittest.TestCase):
    def test_output_contract(self):
        torch.manual_seed(0)
        model = prepare_model_for_inference(TinyNet(), "cpu", warmup_iters=1)
        frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        p = fast_inference_step(frame, model, "cpu", (320, 240))
        self.assertEqual(p.shape, (3,))
        self.assertEqual(p.dtype, np.float32)
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_real_architecture_and_xai_single_pass(self):
        from finetune_engine import FineTuner, FineTuneConfig

        torch.manual_seed(0)
        model = FineTuner(FineTuneConfig(freeze=False))
        model = prepare_model_for_inference(model, "cpu", warmup_iters=0)
        frame = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        p = fast_inference_step(frame, model, "cpu", (320, 240))
        self.assertEqual(p.shape, (3,))
        x = GPUPreprocessor("cpu")(frame, (320, 240))
        logits, masks = forward_with_masks(model, x)
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertEqual(len(masks), 3)
        np.testing.assert_allclose(torch.sigmoid(logits)[0].numpy(), p, atol=1e-5)
        self.assertFalse(model.attention_model.retrieve_masks)  # flags restored
        self.assertFalse(model.attention_model.attention_module2.retrieve_mask)


if __name__ == "__main__":
    unittest.main()
