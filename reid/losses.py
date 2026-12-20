import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLS(nn.Module):
    def __init__(self, eps=0.1):
        super().__init__()
        self.eps = eps

    def forward(self, logits, y):
        logp = F.log_softmax(logits, 1)
        n = logits.shape[1]
        target = torch.full_like(logp, self.eps / n).scatter_(1, y[:, None], 1 - self.eps + self.eps / n)
        return -(target * logp).sum(1).mean()


def pdist2(a, b):
    """Squared euclidean distances."""
    return (a.pow(2).sum(1, keepdim=True) + b.pow(2).sum(1)[None] - 2 * a @ b.t()).clamp_min(0)


def triplet_hard(feat, labels, margin=0.3):
    d = pdist2(feat, feat).clamp_min(1e-12).sqrt()
    same = labels[:, None] == labels[None]
    eye = torch.eye(len(labels), dtype=torch.bool, device=feat.device)
    pos = (same & ~eye)
    if not pos.any():
        return feat.sum() * 0
    ap = (d * pos).max(1).values
    an = d.masked_fill(same, float("inf")).min(1).values
    valid = pos.any(1) & torch.isfinite(an)
    return F.relu(ap - an + margin)[valid].mean() if valid.any() else feat.sum() * 0


def rcr(student, teacher):
    """De-ReID relation-consistent regularisation: keep pairwise cosine similarities of the teacher."""
    s, t = F.normalize(student, dim=1), F.normalize(teacher, dim=1)
    ss, ts = s @ s.t(), t @ t.t()
    off = ~torch.eye(len(s), dtype=torch.bool, device=s.device)
    return (ss - ts)[off].pow(2).mean()


def rcr_bank(student, teacher, bank):
    """Stronger retention: keep the teacher's similarities of each retain sample to a fixed bank of
    teacher anchor features (4096 accessible images) instead of only within the batch."""
    s, t = F.normalize(student, dim=1), F.normalize(teacher, dim=1)
    return (s @ bank.t() - t @ bank.t()).pow(2).mean()


def same_pid_pairs(pids, exclude=None):
    """Boolean [N,N] mask of same-pid pairs, i != j; `exclude` masks extra pairs (e.g. same source image)."""
    m = (pids[:, None] == pids[None]) & ~torch.eye(len(pids), dtype=torch.bool, device=pids.device)
    if exclude is not None:
        m = m & ~exclude
    return m


def dispersion(feat, pids, exclude=None):
    """Mean cosine similarity of same-identity pairs (minimise to break the identity cluster)."""
    z = F.normalize(feat, dim=1)
    m = same_pid_pairs(pids, exclude)
    if not m.any():
        return feat.sum() * 0
    return (z @ z.t())[m].mean()


def trc(f_t, pids_t, f_o, k=20, margin=0.3):
    """De-ReID triplet constraint on normalised features: same-target pairs must be farther apart
    than the K-th nearest accessible sample: [d_K(x, O) - d(x, x+) + margin]_+ ."""
    zt, zo = F.normalize(f_t, dim=1), F.normalize(f_o, dim=1)
    k = min(k, zo.shape[0])
    dp = pdist2(zt, zo).topk(k, dim=1, largest=False).values[:, -1]
    dn = pdist2(zt, zt)
    m = same_pid_pairs(pids_t)
    if not m.any():
        return f_t.sum() * 0
    return F.relu(dp[:, None] - dn + margin)[m].mean()


def supcon(z, pids, tau=0.1, anchor_mask=None):
    """Supervised contrastive loss; anchors restricted to `anchor_mask` (e.g. target samples)."""
    z = F.normalize(z, dim=1)
    logits = z @ z.t() / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(eye, -1e4)
    pos = (pids[:, None] == pids[None]) & ~eye
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    valid = pos.any(1)
    if anchor_mask is not None:
        valid = valid & anchor_mask
    if not valid.any():
        return z.sum() * 0
    loss = -(logp * pos).sum(1) / pos.sum(1).clamp_min(1)
    return loss[valid].mean()


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grad_reverse(x, lam=1.0):
    return _GradReverse.apply(x, lam)
