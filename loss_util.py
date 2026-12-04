import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from decomposer import project_to_tangent

class SigLIPLoss(nn.Module):
    """
    SigLIP-style sigmoid (BCE) alignment loss for image-text embeddings.

    - shared_img: (B, D)
    - shared_txt: (B, D)
    - logits = scale * (img @ txt^T) + bias
    - targets: identity matrix (diag=1, else 0)
    - loss: BCEWithLogits over all BxB pairs
    """

    def __init__(
        self,
        init_logit_scale: float = 10.0,
        init_logit_bias: float = 0.0,
        learnable_scale: bool = True,
        learnable_bias: bool = True,
        use_exp_for_scale: bool = True,
        clamp_logit_scale: tuple[float, float] | None = (1e-3, 100.0),
        eps: float = 1e-8,
        reduction: str = "mean",
    ):
        super().__init__()
        self.use_exp_for_scale = use_exp_for_scale
        self.clamp_logit_scale = clamp_logit_scale
        self.eps = eps
        self.reduction = reduction

        # scale parameterization:
        # - if use_exp_for_scale=True: actual_scale = exp(logit_scale_param)
        # - else: actual_scale = logit_scale_param directly
        if use_exp_for_scale:
            # store log(scale) so scale is always positive
            init_param = math.log(max(init_logit_scale, 1e-6))
        else:
            init_param = init_logit_scale

        self.logit_scale_param = nn.Parameter(
            torch.tensor(init_param, dtype=torch.float32),
            requires_grad=learnable_scale,
        )
        self.logit_bias = nn.Parameter(
            torch.tensor(init_logit_bias, dtype=torch.float32),
            requires_grad=learnable_bias,
        )

    def get_logit_scale(self) -> torch.Tensor:
        if self.use_exp_for_scale:
            scale = self.logit_scale_param.exp()
        else:
            scale = self.logit_scale_param

        if self.clamp_logit_scale is not None:
            lo, hi = self.clamp_logit_scale
            scale = scale.clamp(min=lo, max=hi)
        return scale

    def forward(self, shared_img: torch.Tensor, shared_txt: torch.Tensor) -> torch.Tensor:
        # Normalize onto hypersphere (common for CLIP/SigLIP-style spaces)
        s_i = F.normalize(shared_img, dim=-1, eps=self.eps)
        s_t = F.normalize(shared_txt, dim=-1, eps=self.eps)

        scale = self.get_logit_scale()
        logits = scale * (s_i @ s_t.t()) + self.logit_bias  # (B, B)

        # Positive pairs: diagonal = 1, negatives = 0
        targets = torch.eye(logits.size(0), device=logits.device, dtype=logits.dtype)

        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction=self.reduction)
        return loss

def cs_divergence_kde(x, y, sigma=1.0, eps=1e-12, remove_diag=False):
    """
    x: (B,D) unit-norm image CLS
    y: (B,D) unit-norm text  CLS
    """
    B = x.size(0)

    xx = x @ x.t()
    yy = y @ y.t()
    xy = x @ y.t()

    # ||a-b||^2 = 2 - 2<a,b> for unit vectors
    dist2_xx = (2.0 - 2.0 * xx).clamp_min(0.0)
    dist2_yy = (2.0 - 2.0 * yy).clamp_min(0.0)
    dist2_xy = (2.0 - 2.0 * xy).clamp_min(0.0)

    denom = 2.0 * (sigma ** 2)
    k_xx = torch.exp(-dist2_xx / denom)
    k_yy = torch.exp(-dist2_yy / denom)
    k_xy = torch.exp(-dist2_xy / denom)

    if remove_diag:
        mask = ~torch.eye(B, dtype=torch.bool, device=x.device)
        m_xx = k_xx[mask].mean().clamp_min(eps)
        m_yy = k_yy[mask].mean().clamp_min(eps)
    else:
        m_xx = k_xx.mean().clamp_min(eps)
        m_yy = k_yy.mean().clamp_min(eps)

    m_xy = k_xy.mean().clamp_min(eps)
    return torch.log(m_xx) + torch.log(m_yy) - 2.0 * torch.log(m_xy)

def cs_aligner_loss(x, y, tau=0.07, sigma=1.0):
    x = F.normalize(x, dim=-1)  # CLS normalize
    y = F.normalize(y, dim=-1)

    #loss = clip_infonce(x, y, tau=tau)
    loss =  cs_divergence_kde(x, y, sigma=sigma)
    return loss

def info_nce_loss(s_v, s_t, temperature=0.07):
    """
    s_v, s_t: (B, d)
    """
    s_v = F.normalize(s_v, dim=-1)
    s_t = F.normalize(s_t, dim=-1)

    logits = s_v @ s_t.T / temperature  # (B, B)
    labels = torch.arange(s_v.size(0), device=s_v.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i)

def align_l2(s_v, s_t):
    loss = F.mse_loss(s_v, s_t)
    return loss

def align_ang(
    x: torch.Tensor,
    y: torch.Tensor,
    normalize: bool = True,
    eps: float = 1e-7,
    reduction: str = "mean",     # 'mean' | 'sum' | 'none'
    squared: bool = False,
    normalize_by_pi: bool = True,
) -> torch.Tensor:
    """
    theta(x,y) = arccos( <x,y> / (||x|| ||y||) )
    x, y: (..., D) same shape
    """
    if normalize:
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)

    cos = (x * y).sum(dim=-1)
    cos = cos.clamp(-1.0 + eps, 1.0 - eps)

    theta = torch.acos(cos)  # [0, pi]
    if normalize_by_pi:
        theta = theta / torch.pi
    if squared:
        theta = theta * theta

    if reduction == "mean":
        return theta.mean()
    elif reduction == "sum":
        return theta.sum()
    elif reduction == "none":
        return theta
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

def ortho_loss_dot(s, r=None, m=None, w_sr=1.0, w_sm=1.0, w_rm=1.0):
    # s: (B,D) raw shared -> normalize
    s = F.normalize(s, dim=-1)
    if r is not None and m is not None:
        dot_sr = (s * r).sum(dim=-1)  # (B,)
        dot_sm = (s * m).sum(dim=-1)
        dot_rm = (r * m).sum(dim=-1)
        loss = w_sr * (dot_sr ** 2).mean() + w_sm * (dot_sm ** 2).mean() + w_rm * (dot_rm ** 2).mean()
    elif r is None and m is not None:
        dot_sm = (s * m).sum(dim=-1)
        loss = w_sm * (dot_sm ** 2).mean()
    elif r is not None and m is None:
        dot_sr = (s * r).sum(dim=-1)
        loss = w_sr * (dot_sr ** 2).mean()
    return loss
'''
def project_to_tangent(mu: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # mu: (..., d), unit; v: (..., d)
    # remove radial component along mu
    return v - (v * mu).sum(dim=-1, keepdim=True) * mu
'''
def ortho_loss_tangent(s, r, m, eps=1e-8, w_rm=1.0):
    s = F.normalize(s, dim=-1)
    _, rt = project_to_tangent(s, r)
    _, mt = project_to_tangent(s, m)

    dot = (rt * mt).sum(dim=-1)
    nrt2 = (rt ** 2).sum(dim=-1) + eps
    nmt2 = (mt ** 2).sum(dim=-1) + eps

    return w_rm * (dot ** 2 / (nrt2 * nmt2)).mean()

def mod_loss_geo(x, y):
    dot = (F.normalize(x, dim=-1) * F.normalize(y, dim=-1)).sum().clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    loss = torch.acos(dot)
    return loss

class GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None

def grad_reverse(x, lambd=1.0):
    return GradReverseFn.apply(x, lambd)


import torch
import torch.nn.functional as F

def rafa_loss(
    z_img: torch.Tensor,
    z_txt: torch.Tensor,
    *,
    normalize_feats: bool = True,
    normalize_ref: bool = False,
    prior: str = "gaussian",
) -> torch.Tensor:
    """
    Random Feature Alignment (RaFA) loss from CLIP-Refine.
    Eq. (3): 0.5 * (||z_img - z_ref||^2 + ||z_txt - z_ref||^2), averaged over batch.
    - z_ref is sampled from a shared prior p(z) (default: N(0, I)) and shared per (img, txt) pair.

    Args:
        z_img, z_txt: (B, D) image/text features (student, e.g., after your adapter).
        normalize_feats: if True, L2-normalize z_img/z_txt before loss (often used with CLIP embeddings).
        normalize_ref: if True, L2-normalize sampled reference vectors (optional; paper uses Gaussian prior).
        prior: "gaussian" only (standard normal).

    Returns:
        Scalar loss tensor.
    """
    if z_img.ndim != 2 or z_txt.ndim != 2:
        raise ValueError("z_img and z_txt must be 2D tensors of shape (B, D).")
    if z_img.shape != z_txt.shape:
        raise ValueError(f"Shape mismatch: z_img {z_img.shape} vs z_txt {z_txt.shape}")

    if normalize_feats:
        z_img = F.normalize(z_img, dim=-1)
        z_txt = F.normalize(z_txt, dim=-1)

    B, D = z_img.shape
    device = z_img.device
    dtype = z_img.dtype

    if prior.lower() == "gaussian":
        z_ref = torch.randn((B, D), device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported prior: {prior}. Only 'gaussian' is supported.")

    if normalize_ref:
        z_ref = F.normalize(z_ref, dim=-1)

    # per-sample squared L2 distances
    di = (z_img - z_ref).pow(2).sum(dim=-1)  # (B,)
    dt = (z_txt - z_ref).pow(2).sum(dim=-1)  # (B,)

    return 0.5 * (di + dt).mean()


def _softmax_probs_from_logits(logits: torch.Tensor) -> torch.Tensor:
    # stable softmax probs (B,B)
    return logits.softmax(dim=1)


def hycd_loss(
    z_img_student: torch.Tensor,
    z_txt_student: torch.Tensor,
    z_img_teacher: torch.Tensor,
    z_txt_teacher: torch.Tensor,
    *,
    tau: float = 0.07,
    alpha: float = 0.5,
    normalize_feats: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Hybrid Contrastive-Distillation (HyCD) loss from CLIP-Refine.
    - Teacher probs q come from frozen pre-trained CLIP features.
    - Student probs p come from current (post) features (e.g., after your adapter).
    - Hybrid labels: q_hat = alpha * I + (1 - alpha) * q  (Eq. 8)
    - Loss: KL(q_hat || p) for I->T and T->I, averaged (Eq. 9).

    Args:
        z_img_student, z_txt_student: (B, D) student features.
        z_img_teacher, z_txt_teacher: (B, D) teacher features (frozen CLIP).
        tau: temperature (logits / tau).
        alpha: blend factor between ground-truth identity and teacher distribution.
        normalize_feats: if True, L2-normalize all features before similarity.
        eps: numerical stability for log.

    Returns:
        Scalar loss tensor.
    """
    for name, t in [
        ("z_img_student", z_img_student),
        ("z_txt_student", z_txt_student),
        ("z_img_teacher", z_img_teacher),
        ("z_txt_teacher", z_txt_teacher),
    ]:
        if t.ndim != 2:
            raise ValueError(f"{name} must be 2D (B, D), got {t.ndim}D")
    if z_img_student.shape != z_txt_student.shape:
        raise ValueError("Student img/txt shapes must match.")
    if z_img_teacher.shape != z_txt_teacher.shape:
        raise ValueError("Teacher img/txt shapes must match.")
    if z_img_student.shape[0] != z_img_teacher.shape[0]:
        raise ValueError("Student/Teacher batch size must match.")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1].")

    if normalize_feats:
        z_img_student = F.normalize(z_img_student, dim=-1)
        z_txt_student = F.normalize(z_txt_student, dim=-1)
        z_img_teacher = F.normalize(z_img_teacher, dim=-1)
        z_txt_teacher = F.normalize(z_txt_teacher, dim=-1)

    B = z_img_student.shape[0]
    device = z_img_student.device

    # ---- Student distributions p ----
    logits_s = (z_img_student @ z_txt_student.T) / tau            # (B, B)
    log_p_i2t = F.log_softmax(logits_s, dim=1)                    # over texts
    log_p_t2i = F.log_softmax(logits_s.T, dim=1)                  # over images

    # ---- Teacher distributions q ----
    with torch.no_grad():
        logits_t = (z_img_teacher @ z_txt_teacher.T) / tau        # (B, B)
        q_i2t = _softmax_probs_from_logits(logits_t)              # (B, B)
        q_t2i = _softmax_probs_from_logits(logits_t.T)            # (B, B)

        I = torch.eye(B, device=device, dtype=q_i2t.dtype)        # identity supervision
        qhat_i2t = alpha * I + (1.0 - alpha) * q_i2t
        qhat_t2i = alpha * I + (1.0 - alpha) * q_t2i

        log_qhat_i2t = torch.log(qhat_i2t.clamp_min(eps))
        log_qhat_t2i = torch.log(qhat_t2i.clamp_min(eps))

    # KL(q_hat || p) = sum q_hat * (log q_hat - log p)
    kl_i2t = (qhat_i2t * (log_qhat_i2t - log_p_i2t)).sum(dim=1).mean()
    kl_t2i = (qhat_t2i * (log_qhat_t2i - log_p_t2i)).sum(dim=1).mean()

    return 0.5 * (kl_i2t + kl_t2i)


def clip_refine_loss(
    z_img_student: torch.Tensor,
    z_txt_student: torch.Tensor,
    z_img_teacher: torch.Tensor,
    z_txt_teacher: torch.Tensor,
    *,
    tau: float = 0.07,
    alpha: float = 0.5,
    normalize_feats: bool = True,
    normalize_ref: bool = False,
    w_rafa: float = 1.0,
    w_hycd: float = 1.0,
) -> dict:
    """
    Convenience wrapper: total = w_rafa * RaFA + w_hycd * HyCD
    Returns a dict with components for logging.
    """
    l_rafa = rafa_loss(
        z_img_student, z_txt_student,
        normalize_feats=normalize_feats,
        normalize_ref=normalize_ref,
        prior="gaussian",
    )
    l_hycd = hycd_loss(
        z_img_student, z_txt_student,
        z_img_teacher, z_txt_teacher,
        tau=tau, alpha=alpha,
        normalize_feats=normalize_feats,
    )
    total = w_rafa * l_rafa + w_hycd * l_hycd
    return total