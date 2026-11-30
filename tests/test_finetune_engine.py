import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from finetune_engine import (
    FROZEN_BACKBONE,
    FineTuneConfig,
    FineTuner,
    binary_metrics,
    build_trainer,
    compute_pos_weight,
)
from model.residual_attention_network import ResidualAttentionModel_56


def _caxton_style_checkpoint(path):
    """Mimic a CAXTON Lightning ckpt: attention_model.* + 4 heads fc1..fc4 (2048->3)."""
    torch.manual_seed(123)
    bb = ResidualAttentionModel_56()
    sd = {f"attention_model.{k}": v.clone() for k, v in bb.state_dict().items()}
    sd["attention_model.fc.weight"] = torch.randn(10, 2048)  # original RAN fc
    for i in range(1, 5):
        sd[f"fc{i}.weight"] = torch.randn(3, 2048)
        sd[f"fc{i}.bias"] = torch.randn(3)
    torch.save({"state_dict": sd, "epoch": 3}, path)
    return bb


class TestFineTuner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.caxton_path = os.path.join(cls.tmp, "caxton.ckpt")
        cls.ref_backbone = _caxton_style_checkpoint(cls.caxton_path)

    def test_freeze_policy(self):
        m = FineTuner(FineTuneConfig())
        bb = m.attention_model
        for name in FROZEN_BACKBONE:
            self.assertTrue(all(not p.requires_grad for p in getattr(bb, name).parameters()), name)
        for name in ("residual_block6", "mpool2"):
            self.assertTrue(all(p.requires_grad for p in getattr(bb, name).parameters()), name)
        for h in (m.fc_uniformity, m.fc_continuity, m.fc_adhesion):
            self.assertTrue(all(p.requires_grad for p in h.parameters()))
        prefixes = {n.split(".")[1] if n.startswith("attention_model.") else n.split(".")[0]
                    for n in m.trainable_parameter_names()}
        self.assertEqual(prefixes, {"residual_block6", "mpool2", "fc_uniformity", "fc_continuity", "fc_adhesion"})

    def test_frozen_bn_stays_eval(self):
        m = FineTuner(FineTuneConfig()).train()
        self.assertFalse(m.attention_model.conv1[1].training)
        self.assertFalse(m.attention_model.residual_block5.bn1.training)
        self.assertTrue(m.attention_model.residual_block6.bn1.training)
        self.assertTrue(m.fc_adhesion[1].training)

    def test_load_caxton_4head(self):
        m = FineTuner(FineTuneConfig(), pretrained_ckpt=self.caxton_path)
        rep = m.load_report
        self.assertEqual(rep.backbone_coverage, 1.0)
        self.assertEqual(len(rep.loaded_heads), 0)
        self.assertEqual(sorted(rep.dropped_legacy_heads),
                         sorted(["attention_model.fc.weight"] + [f"fc{i}.{t}" for i in range(1, 5) for t in ("weight", "bias")]))
        ref = self.ref_backbone.state_dict()
        for k, v in m.attention_model.state_dict().items():
            torch.testing.assert_close(v, ref[k])

    def test_load_colab_and_raw_formats(self):
        src = FineTuner(FineTuneConfig(freeze=False))
        p1 = os.path.join(self.tmp, "colab.pt")
        torch.save({"epoch": 17, "model_state_dict": {"model." + k: v for k, v in src.state_dict().items()}}, p1)
        rep = FineTuner(FineTuneConfig()).load_pretrained(p1)
        self.assertEqual(rep.source_format, "colab_model_state_dict")
        self.assertEqual(rep.backbone_coverage, 1.0)
        self.assertEqual(len(rep.loaded_heads), len([k for k in src.state_dict() if k.startswith("fc_")]))
        p2 = os.path.join(self.tmp, "raw_backbone.pt")
        torch.save(self.ref_backbone.state_dict(), p2)
        self.assertEqual(FineTuner(FineTuneConfig()).load_pretrained(p2).backbone_coverage, 1.0)

    def test_refuses_empty_load(self):
        p = os.path.join(self.tmp, "bad.pt")
        torch.save({"state_dict": {"foo.weight": torch.zeros(1)}}, p)
        with self.assertRaises(RuntimeError):
            FineTuner(FineTuneConfig()).load_pretrained(p)

    def test_classifier_compat(self):
        from model.network_module import ParametersClassifier

        m = FineTuner(FineTuneConfig())
        clf = ParametersClassifier()
        clf.load_state_dict(m.export_classifier_state_dict(), strict=True)

    def test_pos_weight(self):
        y = np.array([[1, 1, 0]] * 8 + [[0, 1, 1]] * 2)
        pw = compute_pos_weight(y)
        np.testing.assert_allclose(pw, [0.25, 0.1, 4.0])  # continuity: 0/10 -> clipped to 0.1

    def test_metrics(self):
        probs = np.array([[0.9, 0.9, 0.1], [0.1, 0.9, 0.9]])
        y = np.array([[1, 1, 0], [0, 1, 1]])
        m = binary_metrics(probs, y)
        self.assertAlmostEqual(m["val_acc_uniformity"], 1.0)
        self.assertAlmostEqual(m["val_defect_recall_adhesion"], 1.0)

    def test_add_uca_labels(self):
        import pandas as pd

        from finetune_engine import add_uca_labels

        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src = os.path.join(self.tmp, "caxton.csv")
        pd.DataFrame({
            "img_path": ["a.jpg", "b.jpg", "c.jpg"], "nozzle_tip_x": [1, 2, 3], "nozzle_tip_y": [1, 2, 3],
            "flow_rate_class": [1, 2, 0], "feed_rate_class": [1, 0, 0],
            "z_offset_class": [1, 0, 0], "hotend_class": [1, 1, 0],
        }).to_csv(src, index=False)
        out = add_uca_labels(src, os.path.join(self.tmp, "uca.csv"), os.path.join(repo, "features_mapping.csv"))
        self.assertEqual(out[["uniformity", "continuity", "adhesion"]].values.tolist(), [[1, 1, 1], [0, 1, 1]])

    def test_lightning_step_updates_only_trainable(self):
        torch.manual_seed(0)
        m = FineTuner(FineTuneConfig(pos_weight=[1.0, 2.0, 3.0], l2sp_alpha=1e-3, max_epochs=1),
                      pretrained_ckpt=self.caxton_path)
        frozen_before = m.attention_model.residual_block5.conv2.weight.detach().clone()
        bn_mean_before = m.attention_model.residual_block5.bn1.running_mean.clone()
        train_before = m.attention_model.residual_block6.conv2.weight.detach().clone()
        head_before = m.fc_adhesion[-1].weight.detach().clone()

        x = torch.randn(4, 3, 224, 224)
        y = torch.tensor([[1, 0, 1], [0, 1, 1], [1, 1, 0], [0, 0, 1]])
        ds = torch.utils.data.TensorDataset(x, y)
        dl = torch.utils.data.DataLoader(ds, batch_size=4)
        trainer = build_trainer(max_epochs=1, out_dir=os.path.join(self.tmp, "run"), fast_dev_run=1,
                                enable_progress_bar=False, enable_model_summary=False)
        trainer.fit(m, dl, dl)

        torch.testing.assert_close(m.attention_model.residual_block5.conv2.weight, frozen_before)
        torch.testing.assert_close(m.attention_model.residual_block5.bn1.running_mean, bn_mean_before)
        self.assertFalse(torch.equal(m.attention_model.residual_block6.conv2.weight, train_before))
        self.assertFalse(torch.equal(m.fc_adhesion[-1].weight, head_before))


if __name__ == "__main__":
    unittest.main()
