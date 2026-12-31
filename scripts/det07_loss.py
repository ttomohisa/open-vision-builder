"""Independent K=1 SciPy matching and PyTorch loss. No scene IDs or negative annotations."""
import math

import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F

from det07_plan import require
from generate_detector_training_reference import ious


def clip(x):
    return min(1., max(0., x))


def smaller_overlap(b, t):
    x, y, w, h = b
    cx, cy, tw, th = t
    dx = max(0., min(x+w/2, cx+tw/2) - max(x-w/2, cx-tw/2))
    dy = max(0., min(y+h/2, cy+th/2) - max(y-h/2, cy-th/2))
    return clip(dx * dy / min(w*h, tw*th))


def extra_weight(p, u):
    return .75 * clip((p - .15) / .15) * clip(1 - 2*u) * p * (1-p)


@torch.no_grad()
def detached(logits, boxes, labels, truth):
    # Same FP32 costs, solver, IoU labels and baseline VFL as the pinned reference.
    prob = logits.sigmoid()[:, labels]
    positive = .25 * (1 - prob) ** 2 * -(prob + 1e-8).log()
    negative = .75 * prob ** 2 * -(1 - prob + 1e-8).log()
    _, giou = ious(boxes, truth)
    cost = 2 * (positive - negative) + 5 * torch.cdist(boxes, truth, p=1) - 2 * giou
    require(torch.isfinite(cost).all(), "Non-finite matching cost")
    pi, ti = linear_sum_assignment(cost.numpy())
    scores = torch.zeros_like(logits)
    target = torch.zeros_like(logits)
    if len(pi):
        target[pi, labels[ti]] = 1
        scores[pi, labels[ti]] = ious(boxes[pi], truth[ti])[0].diag()
    base = .75 * logits.sigmoid().pow(2) * (1 - target) + scores
    weight = base.clone()
    # tolist widens each FP32 exactly. Only the final assignment rounds to FP32.
    assigned, targets = set(pi.tolist()), truth.tolist()
    for q, (z, box) in enumerate(zip(logits[:, 0].tolist(), boxes.tolist(), strict=True)):
        if q in assigned:
            continue
        e = math.exp(-z if z >= 0 else z)
        p = 1/(1+e) if z >= 0 else e/(1+e)
        if p <= .15:
            continue
        u = max(smaller_overlap(box, t) for t in targets) if targets else 0.
        delta = extra_weight(p, u)
        if delta:
            weight[q, 0] = base[q, 0].item() + delta
    require(torch.isfinite(weight).all() and not weight.requires_grad, "Invalid VFL weights")
    return scores, base, weight, pi, ti


def loss_and_match(prediction, targets):
    logits, boxes = prediction["logits"], prediction["boxes"]
    labels, truth, review = targets["labels"], targets["boxes"], targets["review"]
    n = len(labels)
    require(review in ("complete", "empty") and (review == "empty") == (n == 0) and n <= 2
            and labels.dtype == torch.long and labels.shape == (n,) and (labels == 0).all(), "Review or labels")
    for a, shape in ((logits, (300, 1)), (boxes, (300, 4)), (truth, (n, 4))):
        require(a.shape == shape and a.device.type == "cpu" and a.dtype == torch.float32 and torch.isfinite(a).all(),
                "Invalid K=1 loss input")
    require((boxes[:, 2:] > 0).all() and (truth[:, 2:] > 0).all()
            and (truth[:, :2] - truth[:, 2:]/2 >= -1e-6).all()
            and (truth[:, :2] + truth[:, 2:]/2 <= 1+1e-6).all(), "Invalid rectangle")
    scores, base, weight, pi, ti = detached(logits, boxes, labels, truth)
    normalizer = max(1, n)
    vfl = F.binary_cross_entropy_with_logits(logits, scores, weight=weight, reduction="sum") / normalizer
    if n:
        l1 = F.l1_loss(boxes[pi], truth[ti], reduction="sum") / normalizer
        giou = (1 - ious(boxes[pi], truth[ti])[1].diag()).sum() / normalizer
    else:
        l1 = boxes.sum() * 0
        giou = boxes.sum() * 0
    losses = dict(vfl=vfl, l1=l1, giou=giou, total=vfl + 5*l1 + 2*giou)
    require(all(torch.isfinite(v) for v in losses.values()), "Non-finite loss")
    matches = dict(predictionIndices=pi.tolist(), targetIndices=ti.tolist())
    # These are the actual pre-correction and BCE weight buffers, not a second matcher.
    return losses, matches, {"base": base.numpy(), "applied": weight.numpy()}
