"""Validation metrics (DDP-safe: accumulate sufficient statistics, all-reduce).

Per task family:
  semantic_segmentation / human_parsing -> mIoU   (confusion matrix)
  saliency_detection                    -> maxF   (256-bin PR histograms)
  depth_estimation                      -> RMSE
  surface_normal                        -> mErr   (mean angular error, deg)
  boundary_detection                    -> maxF   (per-pixel PR proxy; see note)

NOTE on boundary: the paper metric is odsF, which needs BSDS-style boundary
MATCHING (a tolerance + bipartite match between pred/gt edge pixels) -> offline
MATLAB. The meter here is a PER-PIXEL maxF (no matching tolerance), a cheap proxy
that is monotone-ish with odsF and good enough to (a) track boundary on the val
curve and (b) drive per-task best-checkpoint selection. It is NOT the reportable
odsF; keep using the offline tool for paper numbers.

Each meter buffers integer/float accumulators on-device; ``reduce()`` all-reduces
them across ranks, then ``value()`` returns the scalar. ``higher_better`` tells
the caller the metric's polarity (for printing / best-checkpoint logic).
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

SEG_IGNORE_INDEX = 255


def _all_reduce(t):
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


class ConfusionMatrix:
    """mIoU via a CxC confusion matrix (ignore_index masked out)."""

    name = "mIoU"
    higher_better = True

    def __init__(self, num_classes, device):
        self.C = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)

    @torch.no_grad()
    def update(self, pred, label):
        # pred: (B,C,H,W) logits -> argmax; label: (B,H,W) long
        p = pred.argmax(1).view(-1)
        g = label.view(-1)
        keep = (g != SEG_IGNORE_INDEX) & (g >= 0) & (g < self.C)
        idx = self.C * g[keep] + p[keep]
        self.mat += torch.bincount(idx, minlength=self.C ** 2).reshape(self.C, self.C)

    def reduce(self):
        _all_reduce(self.mat)

    def value(self):
        m = self.mat.double()
        inter = m.diag()
        union = m.sum(1) + m.sum(0) - inter
        iou = inter / union.clamp_min(1e-9)
        present = union > 0                      # ignore classes absent from val set
        return (iou[present].mean().item() * 100.0) if present.any() else 0.0


class DepthRMSE:
    name = "RMSE"
    higher_better = False

    def __init__(self, device):
        self.sse = torch.zeros((), dtype=torch.float64, device=device)
        self.n = torch.zeros((), dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, pred, label):
        p = pred[:, 0] if pred.dim() == 4 else pred
        g = label[:, 0] if label.dim() == 4 else label
        mask = g > 0
        if mask.any():
            d = (p[mask].double() - g[mask].double())
            self.sse += (d * d).sum()
            self.n += mask.sum()

    def reduce(self):
        _all_reduce(self.sse)
        _all_reduce(self.n)

    def value(self):
        return math.sqrt((self.sse / self.n.clamp_min(1)).item())


class NormalMErr:
    name = "mErr"
    higher_better = False

    def __init__(self, device):
        self.sum_deg = torch.zeros((), dtype=torch.float64, device=device)
        self.n = torch.zeros((), dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, pred, label):
        # pred: (B,3,H,W) unit; label: (B,3,H,W)
        norm = label.norm(dim=1)
        mask = norm > 0
        gt = label / norm.clamp_min(1e-6).unsqueeze(1)
        dot = (F.normalize(pred, dim=1) * gt).sum(1).clamp(-1.0, 1.0)
        deg = torch.arccos(dot) * (180.0 / math.pi)
        if mask.any():
            self.sum_deg += deg[mask].double().sum()
            self.n += mask.sum()

    def reduce(self):
        _all_reduce(self.sum_deg)
        _all_reduce(self.n)

    def value(self):
        return (self.sum_deg / self.n.clamp_min(1)).item()


class SaliencyMaxF:
    """max F-measure (beta^2=0.3) over 256 thresholds via PR histograms."""

    name = "maxF"
    higher_better = True

    def __init__(self, device, bins=256, beta2=0.3):
        self.bins = bins
        self.beta2 = beta2
        self.device = device
        self.hist_pos = torch.zeros(bins, dtype=torch.float64, device=device)
        self.hist_neg = torch.zeros(bins, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, pred, label):
        # pred: (B,2,H,W) logits -> P(salient); label: (B,H,W) {0,1}
        prob = pred.softmax(1)[:, 1].reshape(-1)
        g = label.reshape(-1)
        b = (prob * (self.bins - 1)).round().long().clamp(0, self.bins - 1)
        pos = g > 0.5
        self.hist_pos += torch.bincount(b[pos], minlength=self.bins).double()
        self.hist_neg += torch.bincount(b[~pos], minlength=self.bins).double()

    def reduce(self):
        _all_reduce(self.hist_pos)
        _all_reduce(self.hist_neg)

    def value(self):
        # threshold t keeps bins >= t. TP/FP = reverse-cumsum of the histograms.
        tp = torch.flip(torch.cumsum(torch.flip(self.hist_pos, [0]), 0), [0])
        fp = torch.flip(torch.cumsum(torch.flip(self.hist_neg, [0]), 0), [0])
        pred_pos = (tp + fp).clamp_min(1e-9)
        gt_pos = self.hist_pos.sum().clamp_min(1e-9)
        prec = tp / pred_pos
        rec = tp / gt_pos
        f = (1 + self.beta2) * prec * rec / (self.beta2 * prec + rec).clamp_min(1e-9)
        return f.max().item()


class BoundaryMaxF:
    """Per-pixel max F-measure (beta^2=0.3) for boundary detection -- a cheap
    proxy for odsF (no boundary-matching tolerance). 1-channel sigmoid edge prob
    vs binary edge GT, scored with the same reverse-cumsum PR histogram as
    SaliencyMaxF. See the module docstring: NOT the reportable odsF."""

    name = "maxF"
    higher_better = True

    def __init__(self, device, bins=256, beta2=0.3):
        self.bins = bins
        self.beta2 = beta2
        self.hist_pos = torch.zeros(bins, dtype=torch.float64, device=device)
        self.hist_neg = torch.zeros(bins, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, pred, label):
        # pred: (B,1,H,W) logits -> sigmoid edge prob; label: (B,1,H,W)|(B,H,W) {0,1}
        prob = pred[:, 0].sigmoid().reshape(-1) if pred.dim() == 4 else pred.sigmoid().reshape(-1)
        g = (label[:, 0] if label.dim() == 4 else label).reshape(-1)
        b = (prob * (self.bins - 1)).round().long().clamp(0, self.bins - 1)
        pos = g > 0.5
        self.hist_pos += torch.bincount(b[pos], minlength=self.bins).double()
        self.hist_neg += torch.bincount(b[~pos], minlength=self.bins).double()

    def reduce(self):
        _all_reduce(self.hist_pos)
        _all_reduce(self.hist_neg)

    def value(self):
        tp = torch.flip(torch.cumsum(torch.flip(self.hist_pos, [0]), 0), [0])
        fp = torch.flip(torch.cumsum(torch.flip(self.hist_neg, [0]), 0), [0])
        pred_pos = (tp + fp).clamp_min(1e-9)
        gt_pos = self.hist_pos.sum().clamp_min(1e-9)
        prec = tp / pred_pos
        rec = tp / gt_pos
        f = (1 + self.beta2) * prec * rec / (self.beta2 * prec + rec).clamp_min(1e-9)
        return f.max().item()


def build_metrics(config, device):
    """task -> meter, following ``config.tasks`` order."""
    meters = {}
    for name, spec in config.tasks.items():
        if name in ("semantic_segmentation", "human_parsing"):
            meters[name] = ConfusionMatrix(spec["channels"], device)
        elif name == "depth_estimation":
            meters[name] = DepthRMSE(device)
        elif name == "surface_normal":
            meters[name] = NormalMErr(device)
        elif name == "saliency_detection":
            meters[name] = SaliencyMaxF(device)
        elif name == "boundary_detection":
            meters[name] = BoundaryMaxF(device)
    return meters
