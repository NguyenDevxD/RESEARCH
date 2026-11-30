"""Task 3 - Selective fine-tuning engine for ResidualAttentionModel_56.

Goal: adapt the classifier to a new material / colour / lighting with little
data while avoiding catastrophic forgetting.

* ``FineTuner`` wraps ``ResidualAttentionModel_56`` with the same 3 heads and
  the SAME parameter names as ``model.network_module.ParametersClassifier``
  (``attention_model.*``, ``fc_uniformity``, ``fc_continuity``,
  ``fc_adhesion``) -> fine-tuned weights load straight into the existing
  inference code.
* ``freeze_backbone()`` freezes ``conv1 ... residual_block5`` (incl. the 3
  attention modules) and only trains ``residual_block6``, ``mpool2`` and the
  ``fc_*`` heads. Frozen BatchNorm layers are kept in eval mode so their running
  statistics are not overwritten by the small new dataset.
* ``load_pretrained`` safely loads CAXTON (4 x ``fc1..fc4`` heads), RESEARCH
  Lightning (3 x ``fc_*``), Colab cell-9 (``model_state_dict``) or raw backbone
  checkpoints, dropping incompatible heads and reporting what was loaded.
* Loss: ``nn.BCEWithLogitsLoss(pos_weight=...)`` per head (imbalance-aware),
  optional per-head weights and optional L2-SP regulariser.

CLI::

    python finetune_engine.py --ckpt caxton.ckpt --csv new_material.csv --data-dir D:/data \
        --replay-csv full_data.csv --replay-fraction 0.3 --epochs 15
"""

from __future__ import annotations

import argparse
import math
import os
import re
import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import pytorch_lightning as pl
except ImportError:  # pragma: no cover
    import lightning.pytorch as pl  # type: ignore

from model.residual_attention_network import ResidualAttentionModel_56

HEAD_NAMES: Tuple[str, str, str] = ("uniformity", "continuity", "adhesion")

# Backbone children in forward order (model/residual_attention_network.py).
BACKBONE_ORDER: Tuple[str, ...] = (
    "conv1", "mpool1",
    "residual_block1", "attention_module1",
    "residual_block2", "attention_module2",
    "residual_block3", "attention_module3",
    "residual_block4", "residual_block5",
    "residual_block6", "mpool2",
)
FROZEN_BACKBONE: Tuple[str, ...] = BACKBONE_ORDER[: BACKBONE_ORDER.index("residual_block5") + 1]
TRAINABLE_BACKBONE: Tuple[str, ...] = ("residual_block6", "mpool2")

# Legacy / incompatible classifier heads that must never be loaded.
_LEGACY_HEAD_RE = re.compile(r"^(fc\d+|attention_model\.fc|classifier|head)(\.|$)")


# ==============================================================================
# Config
# ==============================================================================
@dataclass
class FineTuneConfig:
    lr: float = 1e-4                    # heads
    backbone_lr_mult: float = 0.1       # residual_block6 / mpool2 get lr * mult
    weight_decay: float = 1e-4
    max_epochs: int = 15
    pos_weight: Optional[Sequence[float]] = None   # per head; see compute_pos_weight()
    head_weights: Sequence[float] = (1.0, 1.0, 2.5)  # adhesion weighting from network_module.py
    l2sp_alpha: float = 0.0             # >0 -> penalise drift of unfrozen backbone weights
    head_dropout: float = 0.2
    threshold: float = 0.5
    freeze: bool = True


# ==============================================================================
# Checkpoint utilities
# ==============================================================================
@dataclass
class LoadReport:
    source_format: str
    loaded_backbone: List[str] = field(default_factory=list)
    loaded_heads: List[str] = field(default_factory=list)
    dropped_legacy_heads: List[str] = field(default_factory=list)
    shape_mismatch: List[str] = field(default_factory=list)
    unexpected: List[str] = field(default_factory=list)
    missing_backbone: List[str] = field(default_factory=list)
    backbone_coverage: float = 0.0

    def summary(self) -> str:
        return (
            f"[{self.source_format}] backbone {len(self.loaded_backbone)} tensors "
            f"({self.backbone_coverage:.1%} coverage), heads {len(self.loaded_heads)}, "
            f"dropped legacy heads {len(self.dropped_legacy_heads)}, "
            f"shape mismatch {len(self.shape_mismatch)}, unexpected {len(self.unexpected)}, "
            f"missing backbone {len(self.missing_backbone)}"
        )


def _torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13: no weights_only kwarg
        return torch.load(path, map_location="cpu")
    except Exception:
        # Lightning checkpoints may pickle hparams objects. Only do this for trusted files.
        warnings.warn(f"weights_only load failed for {path}; retrying with full unpickling (trusted file only)")
        return torch.load(path, map_location="cpu", weights_only=False)


def extract_state_dict(ckpt) -> Tuple[Dict[str, torch.Tensor], str]:
    """Return (state_dict, format) for Lightning / Colab cell-9 / raw checkpoints."""
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        return ckpt["state_dict"], "lightning"
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], "colab_model_state_dict"
    if isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt, "raw_state_dict"
    raise ValueError("Unrecognised checkpoint format")


def normalise_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip wrapper prefixes and map bare backbone keys onto ``attention_model.``."""
    out = {}
    for k, v in state_dict.items():
        for prefix in ("module.", "model.", "net.", "_orig_mod."):
            while k.startswith(prefix):
                k = k[len(prefix):]
        if k.split(".", 1)[0] in BACKBONE_ORDER or k.startswith("fc."):
            k = "attention_model." + k  # raw ResidualAttentionModel_56 state dict
        out[k] = v
    return out


# ==============================================================================
# LightningModule
# ==============================================================================
def build_head(num_ftrs: int = 2048, dropout: float = 0.2) -> nn.Sequential:
    """Identical to ParametersClassifier.build_head (keeps state_dict compatible)."""
    return nn.Sequential(
        nn.Linear(num_ftrs, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Linear(128, 1),
    )


class FineTuner(pl.LightningModule):
    def __init__(self, config: Optional[FineTuneConfig] = None, pretrained_ckpt: Optional[str] = None,
                 min_backbone_coverage: float = 0.95):
        super().__init__()
        self.cfg = config or FineTuneConfig()
        self.save_hyperparameters({"config": asdict(self.cfg)})

        self.attention_model = ResidualAttentionModel_56()
        self.fc_uniformity = build_head(dropout=self.cfg.head_dropout)
        self.fc_continuity = build_head(dropout=self.cfg.head_dropout)
        self.fc_adhesion = build_head(dropout=self.cfg.head_dropout)

        pw = self.cfg.pos_weight
        self.register_buffer("pos_weight", torch.as_tensor(pw if pw is not None else [1.0] * 3, dtype=torch.float32))
        self.register_buffer("head_weights", torch.as_tensor(self.cfg.head_weights, dtype=torch.float32))
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight, reduction="none")

        self.load_report: Optional[LoadReport] = None
        if pretrained_ckpt:
            self.load_report = self.load_pretrained(pretrained_ckpt, min_backbone_coverage)
        if self.cfg.freeze:
            self.freeze_backbone()
        self._l2sp_anchor: Dict[str, torch.Tensor] = {}
        if self.cfg.l2sp_alpha > 0:
            self._snapshot_l2sp_anchor()
        self._val_buf: List[Tuple[torch.Tensor, torch.Tensor]] = []

    # ------------------------------------------------------------------ heads
    @property
    def heads(self) -> Dict[str, nn.Module]:
        return {"uniformity": self.fc_uniformity, "continuity": self.fc_continuity, "adhesion": self.fc_adhesion}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.attention_model(x)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        return torch.cat([self.fc_uniformity(feats), self.fc_continuity(feats), self.fc_adhesion(feats)], dim=1)

    # ------------------------------------------------------------- freezing
    def freeze_backbone(self) -> None:
        """Freeze conv1 .. residual_block5; train residual_block6, mpool2, fc_* only."""
        for p in self.parameters():
            p.requires_grad = True
        for name in FROZEN_BACKBONE:
            for p in getattr(self.attention_model, name).parameters():
                p.requires_grad = False
        for name in TRAINABLE_BACKBONE:
            for p in getattr(self.attention_model, name).parameters():
                p.requires_grad = True
        for head in self.heads.values():
            for p in head.parameters():
                p.requires_grad = True
        self._set_frozen_bn_eval()

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

    def _frozen_modules(self) -> Iterable[nn.Module]:
        return (getattr(self.attention_model, n) for n in FROZEN_BACKBONE)

    def _set_frozen_bn_eval(self) -> None:
        for mod in self._frozen_modules():
            for m in mod.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(
                    p.requires_grad for p in m.parameters()
                ):
                    m.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._set_frozen_bn_eval()  # keep running_mean/var of the frozen backbone intact
        return self

    def trainable_parameter_names(self) -> List[str]:
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "frozen": total - trainable}

    # ------------------------------------------------------- checkpoint load
    def load_pretrained(self, ckpt_path: str, min_backbone_coverage: float = 0.95,
                        load_heads: bool = True) -> LoadReport:
        """Load CAXTON (4-head) / RESEARCH (3-head) / raw weights safely.

        * ``fc1..fc4`` (CAXTON), ``attention_model.fc`` and any other legacy head
          are dropped -> the 3 new ``fc_*`` heads keep their fresh init.
        * RESEARCH ``fc_*`` heads are loaded when ``load_heads`` and shapes match.
        * Raises if fewer than ``min_backbone_coverage`` of backbone tensors load.
        """
        raw = _torch_load(ckpt_path) if isinstance(ckpt_path, str) else ckpt_path
        sd, fmt = extract_state_dict(raw)
        sd = normalise_keys(sd)
        own = self.state_dict()
        rep = LoadReport(source_format=fmt)
        to_load: Dict[str, torch.Tensor] = {}

        for k, v in sd.items():
            if _LEGACY_HEAD_RE.match(k):
                rep.dropped_legacy_heads.append(k)
                continue
            if k not in own:
                rep.unexpected.append(k)
                continue
            if tuple(own[k].shape) != tuple(v.shape):
                rep.shape_mismatch.append(f"{k}: ckpt {tuple(v.shape)} vs model {tuple(own[k].shape)}")
                continue
            if k.startswith("attention_model."):
                rep.loaded_backbone.append(k)
                to_load[k] = v
            elif k.startswith("fc_") and load_heads:
                rep.loaded_heads.append(k)
                to_load[k] = v

        backbone_keys = [k for k in own if k.startswith("attention_model.")]
        rep.missing_backbone = sorted(set(backbone_keys) - set(rep.loaded_backbone))
        rep.backbone_coverage = len(rep.loaded_backbone) / max(len(backbone_keys), 1)
        if rep.backbone_coverage < min_backbone_coverage:
            raise RuntimeError(
                f"Backbone coverage {rep.backbone_coverage:.1%} < {min_backbone_coverage:.0%}; "
                f"refusing to fine-tune from a silently-empty model.\n{rep.summary()}"
            )
        self.load_state_dict(to_load, strict=False)
        if self.cfg.l2sp_alpha > 0:
            self._snapshot_l2sp_anchor()
        print("[FineTuner] " + rep.summary())
        return rep

    def export_classifier_state_dict(self) -> Dict[str, torch.Tensor]:
        """state_dict loadable by ``ParametersClassifier.load_state_dict`` (strict)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items()
                if k.startswith(("attention_model.", "fc_"))}

    # ----------------------------------------------------------------- loss
    def _snapshot_l2sp_anchor(self) -> None:
        self._l2sp_anchor = {
            n: p.detach().clone() for n, p in self.attention_model.named_parameters()
            if n.split(".", 1)[0] in TRAINABLE_BACKBONE
        }

    def compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        per_head = self.criterion(logits.float(), y.float()).mean(dim=0)  # (3,)
        loss = (per_head * self.head_weights).sum()
        if self.cfg.l2sp_alpha > 0 and self._l2sp_anchor:
            reg = logits.new_zeros((), dtype=torch.float32)
            for n, p in self.attention_model.named_parameters():
                anchor = self._l2sp_anchor.get(n)
                if anchor is None:
                    continue
                if anchor.device != p.device:  # move the anchor once, not every step
                    anchor = self._l2sp_anchor[n] = anchor.to(p.device)
                reg = reg + ((p.float() - anchor.float()) ** 2).sum()
            loss = loss + 0.5 * self.cfg.l2sp_alpha * reg
        return loss, per_head

    @staticmethod
    def _unpack(batch):
        x, y = batch[0], batch[1]
        return x, y

    def training_step(self, batch, batch_idx):
        x, y = self._unpack(batch)
        logits = self(x)
        loss, per_head = self.compute_loss(logits, y)
        acc = ((torch.sigmoid(logits) > self.cfg.threshold).long() == y.long()).float().mean()
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        self.log("train_acc", acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = self._unpack(batch)
        logits = self(x)
        loss, per_head = self.compute_loss(logits, y)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=x.size(0))
        for i, h in enumerate(HEAD_NAMES):
            self.log(f"val_loss_{h}", per_head[i], on_step=False, on_epoch=True, batch_size=x.size(0))
        self._val_buf.append((torch.sigmoid(logits.float()).detach().cpu(), y.detach().cpu()))
        return loss

    def on_validation_epoch_end(self):
        if not self._val_buf:
            return
        probs = torch.cat([p for p, _ in self._val_buf]).numpy()
        ys = torch.cat([t for _, t in self._val_buf]).numpy().astype(int)
        self._val_buf.clear()
        metrics = binary_metrics(probs, ys, self.cfg.threshold)
        for k, v in metrics.items():
            self.log(k, v, prog_bar=k in ("val_macro_f1", "val_f1_adhesion"))

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self):
        self.on_validation_epoch_end()

    # ------------------------------------------------------------ optimiser
    def configure_optimizers(self):
        head_params = [p for h in self.heads.values() for p in h.parameters() if p.requires_grad]
        bb_params = [p for p in self.attention_model.parameters() if p.requires_grad]
        groups = [{"params": head_params, "lr": self.cfg.lr}]
        if bb_params:
            groups.append({"params": bb_params, "lr": self.cfg.lr * self.cfg.backbone_lr_mult})
        opt = torch.optim.AdamW(groups, weight_decay=self.cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(self.cfg.max_epochs, 1))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


# ==============================================================================
# Metrics / imbalance helpers
# ==============================================================================
def binary_metrics(probs: np.ndarray, y: np.ndarray, threshold: float = 0.5, prefix: str = "val") -> Dict[str, float]:
    """Per-head accuracy, macro-F1 (Good & Bad classes) and defect (label 0) recall."""
    pred = (probs > threshold).astype(int)
    out: Dict[str, float] = {}
    f1s = []
    for i, h in enumerate(HEAD_NAMES):
        yt, yp = y[:, i], pred[:, i]
        f1_cls = []
        for c in (0, 1):
            tp = np.sum((yp == c) & (yt == c))
            fp = np.sum((yp == c) & (yt != c))
            fn = np.sum((yp != c) & (yt == c))
            f1_cls.append(2 * tp / max(2 * tp + fp + fn, 1))
        defect_total = np.sum(yt == 0)
        out[f"{prefix}_acc_{h}"] = float(np.mean(yt == yp))
        out[f"{prefix}_f1_{h}"] = float(np.mean(f1_cls))
        out[f"{prefix}_defect_recall_{h}"] = float(np.sum((yp == 0) & (yt == 0)) / defect_total) if defect_total else float("nan")
        f1s.append(out[f"{prefix}_f1_{h}"])
    out[f"{prefix}_macro_f1"] = float(np.mean(f1s))
    return out


def compute_pos_weight(labels: np.ndarray, clip: Tuple[float, float] = (0.1, 10.0)) -> List[float]:
    """pos_weight_h = #neg / #pos per head (label 1 = Good), clipped for stability."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.shape[1] != 3:
        raise ValueError("labels must have shape (N, 3)")
    pos = labels.sum(axis=0).astype(float)
    neg = labels.shape[0] - pos
    pw = np.where(pos > 0, neg / np.maximum(pos, 1.0), clip[1])
    return [float(v) for v in np.clip(pw, *clip)]


def pos_weight_from_csv(csv_file: str) -> List[float]:
    import pandas as pd

    df = pd.read_csv(csv_file)
    return compute_pos_weight(df[list(HEAD_NAMES)].to_numpy())


CLASS_COLUMNS = ("flow_rate_class", "feed_rate_class", "z_offset_class", "hotend_class")


def add_uca_labels(csv_in: str, csv_out: str, mapping_csv: str = "features_mapping.csv") -> "object":
    """Derive the 3 binary labels from CAXTON's 4 parameter classes.

    Same logic as ``data_process.py``: inner-join on the 4 ``*_class`` columns
    with ``features_mapping.csv`` (24 known combinations). Rows whose
    combination is not in the mapping are dropped (they have no reliable label).
    Use this to turn ``caxton_dataset_final.csv`` (Colab) into a 3-head dataset.
    """
    import pandas as pd

    df = pd.read_csv(csv_in)
    mapping = pd.read_csv(mapping_csv)
    df = df.drop(columns=[c for c in HEAD_NAMES if c in df.columns])
    out = df.merge(mapping, on=list(CLASS_COLUMNS), how="inner")
    out.to_csv(csv_out, index=False)
    print(f"[add_uca_labels] {len(df)} rows -> {len(out)} labelled rows "
          f"({len(df) - len(out)} dropped: combination not in mapping)")
    print(out.groupby(list(HEAD_NAMES)).size().rename("count"))
    return out


# ==============================================================================
# Data + Trainer
# ==============================================================================
def build_finetune_loaders(
    csv_file: str,
    data_dir: str,
    mean: Sequence[float],
    std: Sequence[float],
    batch_size: int = 32,
    val_fraction: float = 0.2,
    crop_size: int = 320,
    replay_csv: Optional[str] = None,
    replay_data_dir: Optional[str] = None,
    replay_fraction: float = 0.0,
    num_workers: int = 2,
    seed: int = 1234,
):
    """New-domain loaders (+ optional replay of old-domain samples against forgetting)."""
    from torch.utils.data import ConcatDataset, DataLoader, Subset
    from torchvision import transforms

    from data.dataset import ParametersDataset

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),  # material / colour shift robustness
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([transforms.Resize(224), transforms.ToTensor(), transforms.Normalize(mean, std)])

    def ds(csv, root, tf, pre=None):
        return ParametersDataset(csv, root, image_dim=(crop_size, crop_size),
                                 pre_crop_transform=pre, post_crop_transform=tf)

    g = torch.Generator().manual_seed(seed)
    full_train = ds(csv_file, data_dir, train_tf, transforms.RandomRotation(5))
    full_eval = ds(csv_file, data_dir, eval_tf)
    perm = torch.randperm(len(full_train), generator=g).tolist()
    n_val = max(1, int(len(perm) * val_fraction))
    train_set: torch.utils.data.Dataset = Subset(full_train, perm[n_val:])
    val_set = Subset(full_eval, perm[:n_val])

    if replay_csv and replay_fraction > 0:
        old = ds(replay_csv, replay_data_dir or data_dir, train_tf)
        n_replay = min(len(old), int(len(train_set) * replay_fraction / max(1e-6, 1 - replay_fraction)))
        idx = torch.randperm(len(old), generator=g)[:n_replay].tolist()
        train_set = ConcatDataset([train_set, Subset(old, idx)])

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return DataLoader(train_set, shuffle=True, drop_last=True, **kw), DataLoader(val_set, **kw)


def build_trainer(max_epochs: int = 15, out_dir: str = "checkpoints/finetune", patience: int = 5,
                  precision: Optional[str] = None, **trainer_kwargs) -> "pl.Trainer":
    from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

    os.makedirs(out_dir, exist_ok=True)
    cuda = torch.cuda.is_available()
    callbacks = [
        EarlyStopping(monitor="val_loss", mode="min", patience=patience),
        ModelCheckpoint(dirpath=out_dir, monitor="val_macro_f1", mode="max", save_top_k=1,
                        filename="finetune-{epoch:02d}-{val_macro_f1:.4f}", auto_insert_metric_name=False),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    kwargs = dict(
        max_epochs=max_epochs,
        accelerator="gpu" if cuda else "cpu",
        devices=1,
        precision=precision or ("16-mixed" if cuda else "32-true"),
        gradient_clip_val=1.0,
        callbacks=callbacks,
        logger=CSVLogger(out_dir, name="logs"),
        log_every_n_steps=10,
    )
    kwargs.update(trainer_kwargs)
    return pl.Trainer(**kwargs)


def load_model_for_inference(ckpt_path: str, map_location: str = "cpu") -> FineTuner:
    """Load any supported checkpoint (incl. fine-tuned ones) into a 3-head model."""
    model = FineTuner(FineTuneConfig(freeze=False))
    rep = model.load_pretrained(ckpt_path, load_heads=True)
    if len(rep.loaded_heads) == 0:
        warnings.warn("Checkpoint has no RESEARCH fc_* heads: outputs are untrained heads!")
    return model.eval().to(map_location)


# ==============================================================================
# CLI
# ==============================================================================
def main() -> None:  # pragma: no cover - requires data
    from closed_loop.fast_inference import CAXTON_MEAN, CAXTON_STD, IMAGENET_MEAN, IMAGENET_STD

    ap = argparse.ArgumentParser(description="Selective fine-tuning (res6 + mpool2 + fc_*)")
    ap.add_argument("--ckpt", required=True, help="CAXTON 4-head or RESEARCH 3-head checkpoint")
    ap.add_argument("--csv", required=True, help="new-domain CSV (img_path, nozzle_tip_x/y, uniformity, continuity, adhesion)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--replay-csv", default=None)
    ap.add_argument("--replay-fraction", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--l2sp", type=float, default=0.0)
    ap.add_argument("--imagenet-norm", action="store_true")
    ap.add_argument("--out", default="checkpoints/finetune")
    args = ap.parse_args()

    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if args.imagenet_norm else (CAXTON_MEAN, CAXTON_STD)
    pw = pos_weight_from_csv(args.csv)
    print(f"pos_weight (neg/pos per head) = {pw}")
    cfg = FineTuneConfig(lr=args.lr, max_epochs=args.epochs, pos_weight=pw, l2sp_alpha=args.l2sp)
    model = FineTuner(cfg, pretrained_ckpt=args.ckpt)
    print("parameters:", model.parameter_counts())
    train_dl, val_dl = build_finetune_loaders(
        args.csv, args.data_dir, mean, std, args.batch_size,
        replay_csv=args.replay_csv, replay_fraction=args.replay_fraction,
    )
    trainer = build_trainer(args.epochs, args.out)
    trainer.fit(model, train_dl, val_dl)
    best = trainer.checkpoint_callback.best_model_path
    print("best checkpoint:", best)
    if best:
        best_model = FineTuner(FineTuneConfig(freeze=False))
        best_model.load_pretrained(best)
        torch.save(best_model.export_classifier_state_dict(), os.path.join(args.out, "classifier_state_dict.pt"))


if __name__ == "__main__":  # pragma: no cover
    main()
