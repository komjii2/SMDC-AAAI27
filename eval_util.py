import torch
import numpy as np
from scipy import linalg
import torch.nn.functional as F

cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
def calculate_fid(a_features, b_features):#,device):
    """
    Calculate FID between two sets of features using PyTorch.
    
    Parameters:
    - a_features: torch.Tensor of shape (N_a, D)
    - b_features: torch.Tensor of shape (N_b, D)
    
    Returns:
    - fid_value: float
    """
    mu_a = torch.mean(a_features, dim=0)
    mu_b = torch.mean(b_features, dim=0)
    
    sigma_a = torch.cov(a_features.T)
    sigma_b = torch.cov(b_features.T)
    
    diff = mu_a - mu_b
    diff_squared = diff.dot(diff)
    
    sigma_a_np = sigma_a.cpu().numpy()
    sigma_b_np = sigma_b.cpu().numpy()
    
    covmean, _ = linalg.sqrtm(sigma_a_np.dot(sigma_b_np), disp=False)
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    trace = torch.trace(sigma_a + sigma_b - 2 * torch.from_numpy(covmean).to(a_features.device))
    
    fid_value = diff_squared.item() + trace.item()
    return fid_value

def calculate_Ret(gen_embs, tgt):
    r5_hit = 0
    r5_miss = 0
    r1_hit = 0
    r1_miss = 0
    cos_sum = 0
    
    norm_src_embs = F.normalize(gen_embs, p=2, dim=1)
    norm_tgt_embs = F.normalize(tgt, p=2, dim=1)
    
    total_len = norm_src_embs.shape[0]
    
    for ret_idx in range(len(norm_src_embs)):
        #ret_idx = torch.tensor(ret_idx).to(device)
        output = cos(norm_src_embs[ret_idx], norm_tgt_embs)
        cos_sum += output[ret_idx]
        values, indices = torch.topk(output, 5)
        #print("top5:",indices)
        #print("real idx:",val_idx)
        if ret_idx in indices or torch.equal(norm_src_embs[ret_idx], norm_tgt_embs[indices[0]]):
            #print("hit")
            r5_hit+=1
        else:
            #print("miss")
            r5_miss+=1
        if ret_idx == indices[0] or torch.equal(norm_src_embs[ret_idx], norm_tgt_embs[indices[0]]):
            r1_hit+=1
        else:
            r1_miss+=1
    cos_mean = cos_sum/total_len
    return r1_hit, r1_miss, r5_hit, r5_miss, cos_mean

def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)

def extrinsic_mean_unit(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    X: (N, D) unit or non-unit vectors.
    Returns unit vector mu on S^{D-1} using normalized Euclidean mean.
    """
    m = X.mean(dim=0)
    return l2_normalize(m, eps=eps)

def log_map_sphere(X: torch.Tensor, mu: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Log map on the unit sphere at basepoint mu.
    X: (N, D), mu: (D,) unit
    Returns V: (N, D) tangent vectors at mu (orthogonal to mu).
    Formula:
      theta = arccos(mu^T x)
      v = theta * (x - cos(theta) mu) / sin(theta)
    """
    X = l2_normalize(X, eps=eps)
    mu = l2_normalize(mu, eps=eps)

    cos = (X @ mu).clamp(-1.0, 1.0)                    # (N,)
    theta = torch.acos(cos)                             # (N,)

    # component orthogonal to mu
    U = X - cos.unsqueeze(-1) * mu.unsqueeze(0)         # (N, D)
    sin = torch.sin(theta).clamp_min(eps)               # (N,)

    V = (theta / sin).unsqueeze(-1) * U                 # (N, D)

    # numerically enforce tangency (mu^T v = 0)
    V = V - (V @ mu).unsqueeze(-1) * mu.unsqueeze(0)
    return V

def cov_matrix(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    X: (N, d) zero-mean assumed or not.
    Returns covariance (d,d) with unbiased=False.
    """
    Xm = X - X.mean(dim=0, keepdim=True)
    return (Xm.t() @ Xm) / (Xm.shape[0] + eps)

def _sqrtm_psd(A: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """
    Matrix square root of PSD matrix A via eigen decomposition.
    """
    # Symmetrize
    A = 0.5 * (A + A.t())
    w, V = torch.linalg.eigh(A)
    w = torch.clamp(w, min=0.0)
    return (V * torch.sqrt(w + eps).unsqueeze(0)) @ V.t()

def gaussian_fid(mu1: torch.Tensor, C1: torch.Tensor,
                 mu2: torch.Tensor, C2: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    """
    Standard FID between Gaussians N(mu1,C1), N(mu2,C2)
    Works in any dimension.
    """
    mu1 = mu1.flatten()
    mu2 = mu2.flatten()

    C1 = 0.5 * (C1 + C1.t()) + eps * torch.eye(C1.shape[0], device=C1.device, dtype=C1.dtype)
    C2 = 0.5 * (C2 + C2.t()) + eps * torch.eye(C2.shape[0], device=C2.device, dtype=C2.dtype)

    diff = mu1 - mu2
    # sqrt(C1*C2)
    sqrtC1 = _sqrtm_psd(C1)
    middle = sqrtC1 @ C2 @ sqrtC1
    sqrt_middle = _sqrtm_psd(middle)

    fid = diff.dot(diff) + torch.trace(C1 + C2 - 2.0 * sqrt_middle)
    return fid

# -------------------------
# (A) Hypersphere-FID: tangent-space FID
# -------------------------
def hypersphere_fid_tangent(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    A: (N,D) samples on/near unit sphere
    B: (M,D)
    Steps:
      1) mu_A, mu_B (unit extrinsic mean)
      2) log-map to tangent spaces at each mean
      3) compute Gaussian FID between tangent distributions
    Note: tangent spaces differ (at mu_A vs mu_B). That's okay because
          we compare their Euclidean stats in their own coordinates.
          For stricter comparability, you can parallel-transport one tangent set (optional),
          but in practice this already works well and is easy to report.
    """
    A = l2_normalize(A, eps=eps)
    B = l2_normalize(B, eps=eps)

    muA = extrinsic_mean_unit(A, eps=eps)
    muB = extrinsic_mean_unit(B, eps=eps)

    VA = log_map_sphere(A, muA, eps=eps)   # (N,D)
    VB = log_map_sphere(B, muB, eps=eps)   # (M,D)

    mA = VA.mean(dim=0)
    mB = VB.mean(dim=0)
    CA = cov_matrix(VA, eps=eps)
    CB = cov_matrix(VB, eps=eps)

    return gaussian_fid(mA, CA, mB, CB)


def centroid_distance(z_v: torch.Tensor, z_t: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    Centroid Distance (CD) = || mean(x) - mean(y) ||_F
    where x,y are L2-normalized embeddings. (I0T, arXiv:2412.14384) :contentReference[oaicite:3]{index=3}
    
    Args:
        z_v, z_t: (N, D)
        normalize: if True, L2-normalize inputs first.
    Returns:
        scalar tensor
    """
    if z_v.ndim != 2 or z_t.ndim != 2:
        raise ValueError("z_v and z_t must be (N, D) tensors.")
    if z_v.shape != z_t.shape:
        raise ValueError(f"Shape mismatch: {z_v.shape} vs {z_t.shape}")

    x = l2_normalize(z_v) if normalize else z_v
    y = l2_normalize(z_t) if normalize else z_t

    mx = x.mean(dim=0)
    my = y.mean(dim=0)
    # Frobenius norm for vectors == L2 norm
    return torch.linalg.vector_norm(mx - my, ord=2)


def l2m(z_v: torch.Tensor, z_t: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    L2M: commonly used modality-gap measure = Euclidean distance between modality centroids.
    (Used/attributed in Mind the Gap; same centroid-gap notion.) :contentReference[oaicite:4]{index=4}

    Args:
        z_v, z_t: (N, D)
        normalize: if True, L2-normalize inputs first.
    Returns:
        scalar tensor
    """
    return centroid_distance(z_v, z_t, normalize=normalize)


def _cosine_dissim_scaled_01(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    d(a,b) = cosine dissimilarity scaled to [0,1].
    For L2-normalized vectors, cos in [-1,1]. We use: d = (1 - cos)/2 in [0,1].
    """
    a = l2_normalize(a, eps=eps)
    b = l2_normalize(b, eps=eps)
    cos = (a * b).sum(dim=-1).clamp(-1.0, 1.0)
    return 0.5 * (1.0 - cos)


def rmg(
    z_v: torch.Tensor,
    z_t: torch.Tensor,
    distance: str = "cosine_01",
    normalize: bool = True,
) -> torch.Tensor:
    r"""
    Relative Modality Gap (RMG), Eq.(1) from arXiv:2404.07983 :contentReference[oaicite:5]{index=5}

    RMG :=  mean_i d(x_i, y_i)
            -----------------------------------------------
            0.5 * mean_{i!=j} d(x_i,x_j) + 0.5 * mean_{i!=j} d(y_i,y_j) + mean_i d(x_i,y_i)

    Paper form:
      numerator = (1/N) Σ_i d(x_i, y_i)
      denom = (1/(2N(N-1))) (Σ_{i!=j} d(x_i,x_j) + Σ_{i!=j} d(y_i,y_j)) + numerator

    Args:
        z_v, z_t: (N, D)
        distance: only "cosine_01" implemented here (paper used cosine dissimilarity scaled to [0,1]) :contentReference[oaicite:6]{index=6}
        normalize: if True, L2-normalize inputs first.
    Returns:
        scalar tensor in [0,1] if distance is cosine_01
    """
    if z_v.ndim != 2 or z_t.ndim != 2:
        raise ValueError("z_v and z_t must be (N, D) tensors.")
    if z_v.shape != z_t.shape:
        raise ValueError(f"Shape mismatch: {z_v.shape} vs {z_t.shape}")

    x = l2_normalize(z_v) if normalize else z_v
    y = l2_normalize(z_t) if normalize else z_t
    n = x.shape[0]
    if n < 2:
        raise ValueError("RMG needs N>=2 to compute intra-modality distances.")

    if distance != "cosine_01":
        raise NotImplementedError("Only distance='cosine_01' is implemented.")

    # numerator: mean matching-pair distance
    d_xy = _cosine_dissim_scaled_01(x, y)        # (N,)
    num = d_xy.mean()

    # pairwise cosine dissimilarities (scaled to [0,1]) for intra-modality
    # cos matrix for normalized vectors: X @ X^T
    sim_xx = (x @ x.T).clamp(-1.0, 1.0)          # (N,N)
    sim_yy = (y @ y.T).clamp(-1.0, 1.0)

    d_xx = 0.5 * (1.0 - sim_xx)                  # (N,N) in [0,1]
    d_yy = 0.5 * (1.0 - sim_yy)

    # exclude diagonal (i==j)
    off_diag_mask = ~torch.eye(n, dtype=torch.bool, device=x.device)

    mean_xx_off = d_xx[off_diag_mask].mean()     # equals (1/(N(N-1))) Σ_{i!=j} d(x_i,x_j)
    mean_yy_off = d_yy[off_diag_mask].mean()

    # 1/(2N(N-1)) * (sum_{i!=j} dxx + sum_{i!=j} dyy) == 0.5*(mean_xx_off + mean_yy_off)
    intra_term = 0.5 * (mean_xx_off + mean_yy_off)

    denom = intra_term + num
    return num / (denom + 1e-12)

def reconstruct_mapping_from_duplicates(image_embs, text_embs, tol=1e-5):
    N = image_embs.shape[0]
    assert text_embs.shape[0] == N, "image_embs and text_embs must have same length"
    
    img_np = image_embs.cpu().numpy()
    
    groups = {}  # key: bytes representation, value: list of indices
    for i in range(N):
        key = img_np[i].round(decimals=6).tobytes()
        if key not in groups:
            groups[key] = []
        groups[key].append(i)
    
    unique_image_embs_list = []
    image_to_text_idx = []
    
    seen = set()
    for i in range(N):
        key = img_np[i].round(decimals=6).tobytes()
        if key in seen:
            continue
        seen.add(key)
        
        cap_indices = groups[key]  
        unique_image_embs_list.append(image_embs[i])
        image_to_text_idx.append(cap_indices)
    
    unique_image_embs = torch.stack(unique_image_embs_list)
    
    total_caps = sum(len(g) for g in image_to_text_idx)
    assert total_caps == N, f"Total caption count mismatch: {total_caps} vs {N}"
    
    print(f"Reconstructed: {len(image_to_text_idx)} unique images, {N} total captions")
    print(f"Caption count distribution:")
    from collections import Counter
    counts = Counter(len(g) for g in image_to_text_idx)
    for k in sorted(counts.keys()):
        print(f"  {k} captions: {counts[k]} images")
    
    return unique_image_embs, text_embs, image_to_text_idx


def calculate_coco_retrieval_robust(unique_image_embs, text_embs, image_to_text_idx):
    img = F.normalize(unique_image_embs, p=2, dim=1)
    txt = F.normalize(text_embs, p=2, dim=1)
    
    M = img.shape[0]  # unique images
    N = txt.shape[0]  # total captions
    
    # Build text → image reverse mapping
    text_to_image_idx = [None] * N
    for img_idx, cap_indices in enumerate(image_to_text_idx):
        for cap_idx in cap_indices:
            text_to_image_idx[cap_idx] = img_idx
    
    # Sanity check
    assert all(x is not None for x in text_to_image_idx), \
        "Some captions are not assigned to any image"
    
    # Similarity matrix
    sim = img @ txt.T  # (M, N)
    
    # ===== I2T: M queries, multiple GT per query =====
    i2t_topk = sim.topk(5, dim=1).indices  # (M, 5)
    
    i2t_r1, i2t_r5 = 0, 0
    for img_idx in range(M):
        gt_caps = set(image_to_text_idx[img_idx])
        topk = i2t_topk[img_idx].tolist()
        
        if topk[0] in gt_caps:
            i2t_r1 += 1
        if any(t in gt_caps for t in topk[:5]):
            i2t_r5 += 1
    
    i2t_r1 = i2t_r1 / M * 100
    i2t_r5 = i2t_r5 / M * 100
    
    # ===== T2I: N queries, single GT per query =====
    sim_t2i = sim.T  # (N, M)
    t2i_topk = sim_t2i.topk(5, dim=1).indices  # (N, 5)
    
    t2i_r1, t2i_r5 = 0, 0
    for cap_idx in range(N):
        gt_img = text_to_image_idx[cap_idx]
        topk = t2i_topk[cap_idx].tolist()
        
        if topk[0] == gt_img:
            t2i_r1 += 1
        if gt_img in topk:
            t2i_r5 += 1
    
    t2i_r1 = t2i_r1 / N * 100
    t2i_r5 = t2i_r5 / N * 100
    
    return {
        "i2t_r1": i2t_r1,
        "i2t_r5": i2t_r5,
        "t2i_r1": t2i_r1,
        "t2i_r5": t2i_r5,
        "num_images": M,
        "num_captions": N,
    }