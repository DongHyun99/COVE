"""Multi-task losses.

``task_loss`` is the scalar training loss per task (L_task = sum_t w_t * task_loss_t):
  semantic segmentation  CE + 1.5 Lovasz-Softmax
  human parsing          CE + 1.5 soft Dice
  saliency               class-balanced CE
  boundary               per-image class-balanced BCE (HED)
  depth                  L1 + 0.5 multi-scale gradient matching
  surface normal         L1 + w * (1 - cos)   (w = 10 on NYUD-v2, 0 on PASCAL-Context)

``pixel_loss`` is the per-pixel loss l_t used by Counterfactual Credit Assignment
(Eq. 10). It keeps the per-pixel part of each task loss (region-level Lovasz/Dice and
the depth gradient term have no per-pixel form).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from cove.config import COVEConfig

IGNORE_INDEX = 255
CLASSIFICATION_TASKS = ("semantic_segmentation", "human_parsing", "saliency_detection")


def _squeeze(label):
    return label[:, 0] if label.dim() == 4 and label.shape[1] == 1 else label


def _grad_l1(pred, target, mask):
    loss = pred.sum() * 0.0
    for dim in (1, 2):
        n = pred.shape[dim]
        dp = pred.narrow(dim, 1, n - 1) - pred.narrow(dim, 0, n - 1)
        dt = target.narrow(dim, 1, n - 1) - target.narrow(dim, 0, n - 1)
        m = mask.narrow(dim, 1, n - 1) & mask.narrow(dim, 0, n - 1)
        if m.any():
            loss = loss + (dp - dt).abs()[m].mean()
    return loss


def depth_gradient_loss(pred, target, mask, scales: int = 4):
    """Multi-scale gradient matching (MiDaS-style)."""
    p, t, m = pred.unsqueeze(1), target.unsqueeze(1), mask.float().unsqueeze(1)
    total = pred.sum() * 0.0
    for s in range(scales):
        total = total + _grad_l1(p[:, 0], t[:, 0], m[:, 0] > 0.5)
        if s < scales - 1:
            p, t, m = F.avg_pool2d(p, 2), F.avg_pool2d(t, 2), F.avg_pool2d(m, 2)
    return total / scales


def _lovasz_grad(gt_sorted):
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if len(gt_sorted) > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax(logits, label):
    """Lovasz-Softmax over classes present in the batch (Berman et al. 2018)."""
    C = logits.shape[1]
    probs = logits.softmax(1).permute(0, 2, 3, 1).reshape(-1, C)
    lab = label.reshape(-1)
    valid = lab != IGNORE_INDEX
    probs, lab = probs[valid], lab[valid]
    losses = []
    for c in range(C):
        fg = (lab == c).float()
        if fg.sum() == 0:
            continue
        errors, perm = torch.sort((fg - probs[:, c]).abs(), 0, descending=True)
        losses.append(torch.dot(errors, _lovasz_grad(fg[perm])))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def dice_loss(logits, label, eps: float = 1.0):
    C = logits.shape[1]
    valid = (label != IGNORE_INDEX).unsqueeze(1).float()
    onehot = F.one_hot(label.masked_fill(label == IGNORE_INDEX, 0).long(), C).permute(0, 3, 1, 2).float()
    prob, onehot = logits.softmax(1) * valid, onehot * valid
    inter = (prob * onehot).sum((0, 2, 3))
    card = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1.0 - ((2 * inter + eps) / (card + eps)).mean()


def _saliency_class_weights(pred, label):
    """Inverse-frequency class weights [w_bg, w_fg] = [n_fg / n, n_bg / n], or None if degenerate."""
    valid = label[label != IGNORE_INDEX]
    n_pos, n_neg = (valid == 1).sum(), (valid == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return None
    total = float(valid.numel())
    return torch.stack((n_pos / total, n_neg / total)).to(pred.dtype)


def _boundary_weights(label, valid):
    B = label.shape[0]
    pos = (label > 0.5) & valid
    neg = (label <= 0.5) & valid
    n_pos = pos.view(B, -1).sum(1).clamp_min(1).float()
    n_neg = neg.view(B, -1).sum(1).clamp_min(1).float()
    beta = (n_neg / (n_pos + n_neg)).view(B, 1, 1)
    return torch.where(pos, beta, torch.where(neg, 1.0 - beta, torch.zeros_like(beta)))


def task_loss(task: str, pred, label, config: COVEConfig):
    if task in CLASSIFICATION_TASKS:
        label = label.long()
        if task == "saliency_detection" and config.sal_balanced_ce:
            if (label != IGNORE_INDEX).sum() == 0:
                return pred.sum() * 0.0
            return F.cross_entropy(pred, label, weight=_saliency_class_weights(pred, label),
                                   ignore_index=IGNORE_INDEX)
        loss = F.cross_entropy(pred, label, ignore_index=IGNORE_INDEX)
        if task == "semantic_segmentation" and config.seg_lovasz_weight > 0:
            loss = loss + config.seg_lovasz_weight * lovasz_softmax(pred, label)
        if task == "human_parsing" and config.parsing_dice_weight > 0:
            loss = loss + config.parsing_dice_weight * dice_loss(pred, label)
        return loss
    if task == "boundary_detection":
        label = _squeeze(label).float()
        valid = label != IGNORE_INDEX
        weight = _boundary_weights(label, valid)
        bce = F.binary_cross_entropy_with_logits(pred[:, 0], label, weight=weight, reduction="sum")
        return bce / valid.sum().clamp_min(1)
    if task == "depth_estimation":
        label, p = _squeeze(label).float(), pred[:, 0]
        mask = label > 0
        if not mask.any():
            return p.sum() * 0.0
        loss = F.l1_loss(p[mask], label[mask])
        if config.depth_grad_weight > 0:
            loss = loss + config.depth_grad_weight * depth_gradient_loss(p, label, mask)
        return loss
    if task == "surface_normal":
        label = label.float()
        norm = label.norm(dim=1, keepdim=True)
        mask = norm[:, 0] > 0
        label = label / norm.clamp_min(1e-6)
        if not mask.any():
            return pred.sum() * 0.0
        loss = (pred - label).abs().mean(dim=1)[mask].mean()
        if config.normal_cos_weight > 0:
            cos = (pred * label).sum(dim=1).clamp(-1.0, 1.0)
            loss = loss + config.normal_cos_weight * (1.0 - cos)[mask].mean()
        return loss
    raise KeyError(f"no loss for task {task!r}")


def pixel_loss(task: str, pred, label, config: COVEConfig):
    """Per-pixel loss map and validity mask, both (B, H, W)."""
    if task in CLASSIFICATION_TASKS:
        label = label.long()
        weight = None
        if task == "saliency_detection" and config.sal_balanced_ce:
            weight = _saliency_class_weights(pred, label)
        loss = F.cross_entropy(pred, label, weight=weight, ignore_index=IGNORE_INDEX, reduction="none")
        return loss, label != IGNORE_INDEX
    if task == "boundary_detection":
        label = _squeeze(label).float()
        valid = label != IGNORE_INDEX
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], label, weight=_boundary_weights(label, valid),
                                                  reduction="none")
        return loss, valid
    if task == "depth_estimation":
        label = _squeeze(label).float()
        return (pred[:, 0] - label).abs(), label > 0
    if task == "surface_normal":
        label = label.float()
        norm = label.norm(dim=1, keepdim=True)
        label = label / norm.clamp_min(1e-6)
        loss = (pred - label).abs().mean(dim=1)
        if config.normal_cos_weight > 0:
            loss = loss + config.normal_cos_weight * (1.0 - (pred * label).sum(dim=1).clamp(-1.0, 1.0))
        return loss, norm[:, 0] > 0
    raise KeyError(f"no loss for task {task!r}")


def multitask_loss(predictions: dict, labels: dict, config: COVEConfig):
    """L_task = sum_t w_t * task_loss_t. Returns (total, {task: loss})."""
    per_task = {t: task_loss(t, predictions[t], labels[t], config) for t in predictions if t in labels}
    total = sum(config.tasks[t]["weight"] * loss for t, loss in per_task.items())
    return total, per_task
