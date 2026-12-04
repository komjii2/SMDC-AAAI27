import geotorch
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiStepReprojectComposer(nn.Module):
    """
    Multi-step re-projection flow:
        x0 = s
        u_k = Proj_{T_{x_k}}(m)
        x_{k+1} = ExpMap(x_k, (tau/K) * u_k)    (or retraction)
    """

    def __init__(
        self,
        steps: int = 8,          # K
        tau: float = 1.0,        # total "time" of the flow (dt = tau/steps)
        eps: float = 1e-8,
        clamp_step: float | None = None,  # e.g., 0.5 to clamp per-step norm (radians)
    ):
        super().__init__()
        assert steps >= 1
        self.steps = steps
        self.tau = tau
        self.eps = eps
        self.clamp_step = clamp_step

    def _one_step(self, x: torch.Tensor, m: torch.Tensor, dt: float) -> torch.Tensor:
        # Re-project m onto tangent at current point x
        _, u = project_to_tangent(x, m)  # (B,D), tangent at x
        v = dt * u

        if self.clamp_step is not None:
            # Clamp v norm to avoid too-large jumps per step
            v_norm = v.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            maxn = float(self.clamp_step)
            scale = torch.clamp(maxn / v_norm, max=1.0)
            v = v * scale

        return exp_map(x, v)#x+v#

    def forward(self, s: torch.Tensor, m: torch.Tensor, return_traj: bool = False) -> dict:
        """
        s: (B,D) semantic embedding (should be unit; will be normalized)
        m: (B,D) modality bias (ambient; not necessarily tangent)
        return:
          z_ms: (B,D) composed embedding after multi-step flow
          (optional) traj: (K+1,B,D)
        """
        
        x = s
        dt = self.tau / float(self.steps)

        traj = [x] if return_traj else None

        for _ in range(self.steps):
            x = self._one_step(x, m, dt)

        
        return x

class MultiStepReprojectComposerK(nn.Module):
    """
    Adaptive multi-step re-projection flow (A):
        - Choose steps K so that per-step geodesic length <= delta (radians).
        - Default delta = 0.05 rad.

        x0 = s
        u_k = Proj_{T_{x_k}}(m)
        x_{k+1} = ExpMap(x_k, (tau/K) * u_k)

    Notes:
      - K is computed per-sample from the initial projected norm ||Proj_{T_s}(m)||.
      - We run up to K_max across the batch and mask samples that already finished.
    """

    def __init__(
        self,
        tau: float = 1.0,
        delta: float = 0.0001,      # max per-step norm in radians
        eps: float = 1e-8,
        max_steps: int = 256,     # safety cap
        use_extra_clamp: bool = True,  # clamp after recomputing u_k (just in case)
    ):
        super().__init__()
        assert tau > 0
        assert delta > 0
        assert max_steps >= 1
        self.tau = float(tau)
        self.delta = float(delta)
        self.eps = float(eps)
        self.max_steps = int(max_steps)
        self.use_extra_clamp = bool(use_extra_clamp)

    def _compute_steps(self, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        # K_i = ceil( || tau * Proj_{T_s}(m) || / delta ), clipped to [1, max_steps]
        _, u0 = project_to_tangent(s, m, eps=self.eps)
        total_len = (self.tau * u0).norm(dim=-1)  # (B,)
        K = torch.ceil(total_len / self.delta).to(dtype=torch.long)
        K = torch.clamp(K, min=1, max=self.max_steps)
        return K  # (B,)

    def _one_step(self, x: torch.Tensor, m: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # dt: (B,1)
        _, u = project_to_tangent(x, m, eps=self.eps)  # tangent at current x
        v = dt * u  # (B,D)

        if self.use_extra_clamp:
            v_norm = v.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            scale = torch.clamp(self.delta / v_norm, max=1.0)
            v = v * scale

        return exp_map_sphere(x, v, eps=self.eps)

    @torch.no_grad()
    def _sanity_check_step_norms(self, s: torch.Tensor, m: torch.Tensor, K: torch.Tensor):
        # Optional: quick check that the *initial* step size upper bound holds.
        _, u0 = project_to_tangent(s, m, eps=self.eps)
        dt0 = (self.tau / K.to(dtype=s.dtype)).unsqueeze(-1)  # (B,1)
        v0 = dt0 * u0
        vmax = v0.norm(dim=-1).max().item()
        return vmax

    def forward(self, s: torch.Tensor, m: torch.Tensor, return_traj: bool = False):
        """
        s: (B,D) semantic embedding (will be normalized)
        m: (B,D) modality bias (ambient)
        return:
          x: (B,D) composed embedding after adaptive multi-step flow
          (optional) traj: (T+1,B,D) where T = max(K_i) in batch
        """
        assert s.ndim == 2 and m.ndim == 2 and s.shape == m.shape
        B, D = s.shape

        x = F.normalize(s, dim=-1, eps=self.eps)
        K = self._compute_steps(x, m)  # (B,)
        Kmax = int(K.max().item())

        # Per-sample dt
        dt = (self.tau / K.to(dtype=x.dtype)).unsqueeze(-1)  # (B,1)

        traj = [x] if return_traj else None

        # Masked loop: only update samples where t < K_i
        for t in range(Kmax):
            active = (t < K).to(dtype=x.dtype).unsqueeze(-1)  # (B,1) in {0,1}
            x_next = self._one_step(x, m, dt)
            x = active * x_next + (1.0 - active) * x  # keep finished samples unchanged
            if return_traj:
                traj.append(x)

        if return_traj:
            traj = torch.stack(traj, dim=0)  # (Kmax+1,B,D)
            return {"z_ms": x, "traj": traj, "K": K}

        return {"z_ms": x, "K": K}


def slerp(s, r, t):
    """
    Spherical Linear Interpolation
    s, r: (B, D) unit vectors
    t: (B, 1) or scalar interpolation factor (0~1)
    """
    # Cosine similarity
    cos_omega = torch.sum(s * r, dim=-1, keepdim=True)
    
    cos_omega = torch.clamp(cos_omega, -1.0 + 1e-7, 1.0 - 1e-7)
    
    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)
    
    res_slerp = (torch.sin((1.0 - t) * omega) / sin_omega) * s + \
                (torch.sin(t * omega) / sin_omega) * r
    
    # Lerp fallback
    res_lerp = (1.0 - t) * s + t * r
    res_lerp = F.normalize(res_lerp, dim=-1)
    
    mask = (sin_omega > 1e-4).float()
    return mask * res_slerp + (1 - mask) * res_lerp

def safe_acos(x: torch.Tensor) -> torch.Tensor:
    return torch.acos(x.clamp(-1.0 + 1e-6, 1.0 - 1e-6))


# -------------------------
# Sphere geometry: exp/log on S^{d-1}
# We treat points as unit vectors in R^d.
# Tangent space at mu: vectors orthogonal to mu.
# -------------------------
def project_to_tangent(mu: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # mu: (..., d), unit; v: (..., d)
    # remove radial component along mu
    rho = (v * mu).sum(dim=-1, keepdim=True)
    out = v - rho * mu
    return rho, out 


def exp_map(mu: torch.Tensor, v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Exponential map on the sphere at base point mu.
    mu: (d,) or (B,d) unit
    v : tangent vector at mu (same shape)
    returns: point on sphere with same shape
    """
    _, v = project_to_tangent(mu, v)
    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(eps)
    # exp_mu(v) = cos(||v||) mu + sin(||v||) v/||v||
    
    return F.normalize(torch.cos(v_norm) * mu + torch.sin(v_norm) * (v / v_norm), p=2, dim=-1)


def log_map(mu: torch.Tensor, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Logarithm map on the sphere at base point mu.
    mu: (d,) or (B,d) unit
    x : (d,) or (B,d) unit
    returns: tangent vector at mu
    """
    mu = F.normalize(mu, p=2, dim=-1)
    x = F.normalize(x, p=2, dim=-1)
    dot = (mu * x).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = safe_acos(dot)  # geodesic distance
    # v = theta * (x - dot*mu) / ||x - dot*mu||
    u = x - dot * mu
    u_norm = u.norm(dim=-1, keepdim=True).clamp_min(eps)
    v = theta * (u / u_norm)
    _, out = project_to_tangent(mu, v)
    return out

def geodesic_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)
    return safe_acos((x * y).sum(dim=-1))

class Decomposer(nn.Module):
    """
    z_v, z_t ∈ R^d 를
    s(shared) + m(modality)
    """
    def __init__(self, args):
        super().__init__()
        self.dim = args.dim #input embedding dimension
        self.dec_opt = args.dec_opt #smr, sm, sr, s, m #2 way or 3 way #2stage or 1stage
        self.cls_l = args.cls_l
        w_s_opt = args.w_s_opt.split("_")[0] #mlp, lin, orth, res
        w_m_opt = args.w_m_opt.split("_")[0] #mlp, lin, orth, res
        w_r_opt = args.w_r_opt.split("_")[0] #mlp, lin, orth, res
        
        if args.w_s_opt.split("_")[1] == "false":
            b_s_opt = False
        else: 
            b_s_opt = True
        if args.w_m_opt.split("_")[1] == "false":
            b_m_opt = False
        else: 
            b_m_opt = True
        if args.w_r_opt.split("_")[1] == "false":
            b_r_opt = False
        else: 
            b_r_opt = True
        
        if args.w_s_opt.split("_")[2] == "false":
            i_s_opt = False
        else: 
            i_s_opt = True
        if args.w_m_opt.split("_")[2] == "false":
            i_m_opt = False
        else: 
            i_m_opt = True
        if args.w_r_opt.split("_")[2] == "false":
            i_r_opt = False
        else: 
            i_r_opt = True

        self.w_share = args.w_share #smr, sm, sr, mr, r, s, m, none
        self.c_opt = args.c_opt #tt, st, at, none
        self.c_split = args.c_split #tt, st, at, none
        self.c_m_opt = args.c_m_opt
        if self.c_m_opt == "ms":
            self.MSC = MultiStepReprojectComposer(steps=args.c_ms, tau=1.0)
        if self.c_m_opt == "fms":
            self.MSC = MultiStepReprojectComposerK()
        if self.c_opt == 'st':
            if self.c_split:
                self.t_logit_img = nn.Parameter(torch.tensor(0.0)) # sigmoid(0) = 0.5
                self.t_logit_txt = nn.Parameter(torch.tensor(0.0)) # sigmoid(0) = 0.5
            else:
                self.t_logit = nn.Parameter(torch.tensor(0.0)) # sigmoid(0) = 0.5
            
        elif self.c_opt == 'at':
            if self.c_split:
                self.alpha_img = nn.Parameter(torch.tensor(1.0))
                self.beta_img = nn.Parameter(torch.tensor(0.5))
                self.alpha_txt = nn.Parameter(torch.tensor(1.0))
                self.beta_txt = nn.Parameter(torch.tensor(0.5))
            else:
                self.alpha = nn.Parameter(torch.tensor(1.0))
                self.beta = nn.Parameter(torch.tensor(0.5)) 

        #self.c_stoch = args.c_stoch    
        if self.dec_opt == 'smr':    
            if self.w_share == 'none':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r_img =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                self.w_r_txt =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")
                if w_r_opt == 'orth':    
                    geotorch.orthogonal(self.w_r_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_r_txt, "weight", triv="cayley")

            elif self.w_share == 'smr':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r =self.make_layer(w_r_opt, b_r_opt, i_r_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r, "weight", triv="cayley")

            elif self.w_share == 'sm':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r_img =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                self.w_r_txt =self.make_layer(w_r_opt, b_r_opt, i_r_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_r_txt, "weight", triv="cayley")

            elif self.w_share == 'sr':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r =self.make_layer(w_r_opt, b_r_opt, i_r_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r, "weight", triv="cayley")
            
            elif self.w_share == 'mr':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r, "weight", triv="cayley")
            
            elif self.w_share == 'r':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r =self.make_layer(w_r_opt, b_r_opt, i_r_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r, "weight", triv="cayley")
            
            elif self.w_share == 's':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r_img =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                self.w_r_txt =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_r_txt, "weight", triv="cayley")
                
            elif self.w_share == 'm':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_r_img =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                self.w_r_txt =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")
                if w_r_opt == 'orth':                    
                    geotorch.orthogonal(self.w_r_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_r_txt, "weight", triv="cayley")
            else:
                print("ERROR with wrong [[[w_share]]]")
                input()
        elif self.dec_opt == 'sm':
            if self.w_share == 'none':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")

            elif self.w_share == 'sm':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_s_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")
            elif self.w_share == 's':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")

            elif self.w_share == 'm':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_m_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")

            else:
                print("ERROR with wrong [[[w_share]]]")
                input()
        elif self.dec_opt == 'sr':  
            if self.w_share == 'none':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_r_img =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                self.w_r_txt =self.make_layer(w_r_opt, b_r_opt, i_r_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_r_txt, "weight", triv="cayley")

            elif self.w_share == 'sr':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_r =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r, "weight", triv="cayley")

            elif self.w_share == 'r':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_r =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r, "weight", triv="cayley")

            elif self.w_share == 's':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_r_img =self.make_layer(w_r_opt, b_r_opt, i_r_opt)
                self.w_r_txt =self.make_layer(w_r_opt, b_r_opt, i_r_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")
                if w_r_opt == 'orth':
                    geotorch.orthogonal(self.w_r_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_r_txt, "weight", triv="cayley")

        elif self.dec_opt == 's':  
            if self.w_share == 'none':
                self.w_s_img =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                self.w_s_txt =self.make_layer(w_s_opt, b_s_opt, i_s_opt)
                    
                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_s_txt, "weight", triv="cayley")
                    
            elif self.w_share == 's':
                self.w_s =self.make_layer(w_s_opt, b_s_opt, i_s_opt)

                if w_s_opt == 'orth':
                    geotorch.orthogonal(self.w_s, "weight", triv="cayley")

            else:
                print("ERROR with wrong [[[w_share]]]")
                input()
        elif self.dec_opt == 'm':  
            if self.w_share == 'none':
                self.w_m_img =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                self.w_m_txt =self.make_layer(w_m_opt, b_m_opt, i_m_opt)

                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m_img, "weight", triv="cayley")
                    geotorch.orthogonal(self.w_m_txt, "weight", triv="cayley")

            elif self.w_share == 'm':
                self.w_m =self.make_layer(w_m_opt, b_m_opt, i_m_opt)
                    
                if w_m_opt == 'orth':
                    geotorch.orthogonal(self.w_m, "weight", triv="cayley")
            else:
                print("ERROR with wrong [[[w_share]]]")
                input()
        else:
            print("ERROR with wrong [[[dec_opt]]]")
            input()

        # modality classifier: 2-class (image / text)
        if self.cls_l == 1:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 1),
            )

        elif self.cls_l == 2:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 256),
                nn.GELU(),
                nn.Linear(256, 1),
            )

        elif self.cls_l == 3:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 512),
                nn.GELU(),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Linear(256, 1),
            )

        elif self.cls_l == 4:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 512),
                nn.GELU(),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )

        elif self.cls_l == 5:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 512),
                nn.GELU(),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        elif self.cls_l == 6:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 512),
                nn.GELU(),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )

        elif self.cls_l == 7:
            self.mod_classifier = nn.Sequential(
                nn.Linear(self.dim, 512),
                nn.GELU(),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 32),
                nn.GELU(),
                nn.Linear(32, 16),
                nn.GELU(),
                nn.Linear(16, 1),
            )

    def decompose(self, z_v, z_t):
        if self.dec_opt == 'smr':
            if self.w_share == 'none':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
                r_v = self.w_r_img(z_v)
                r_t = self.w_r_txt(z_t)
            elif self.w_share == 'smr':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
                r_v = self.w_r(z_v)
                r_t = self.w_r(z_t)
            elif self.w_share == 'sm':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
                r_v = self.w_r_img(z_v)
                r_t = self.w_r_txt(z_t)
            elif self.w_share == 'sr':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
                r_v = self.w_r(z_v)
                r_t = self.w_r(z_t)
            elif self.w_share == 'mr':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
                r_v = self.w_r(z_v)
                r_t = self.w_r(z_t)
            elif self.w_share == 's':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
                r_v = self.w_r_img(z_v)
                r_t = self.w_r_txt(z_t)
            elif self.w_share == 'm':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
                r_v = self.w_r_img(z_v)
                r_t = self.w_r_txt(z_t)
            elif self.w_share == 'r':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
                r_v = self.w_r(z_v)
                r_t = self.w_r(z_t)
        elif self.dec_opt == 'sm':
            r_v = None
            r_t = None
            if self.w_share == 'none':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
            elif self.w_share == 'sm':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
            elif self.w_share == 's':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
            elif self.w_share == 'm':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
        elif self.dec_opt == 'sr':
            m_v = None
            m_t = None
            if self.w_share == 'none':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                r_v = self.w_r_img(z_v)
                r_t = self.w_r_txt(z_t)
            elif self.w_share == 'sr':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                r_v = self.w_r(z_v)
                r_t = self.w_r(z_t)
            elif self.w_share == 's':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
                r_v = self.w_r_img(z_v)
                r_t = self.w_r_txt(z_t)
            elif self.w_share == 'r':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
                r_v = self.w_r(z_v)
                r_t = self.w_r(z_t)
        elif self.dec_opt == 'm':
            r_v = None
            r_t = None
            s_v = None
            s_t = None
            if self.w_share == 'none':
                m_v = self.w_m_img(z_v)
                m_t = self.w_m_txt(z_t)
            elif self.w_share == 'm':
                m_v = self.w_m(z_v)
                m_t = self.w_m(z_t)
        elif self.dec_opt == 's':
            r_v = None
            r_t = None
            m_v = None
            m_t = None
            if self.w_share == 'none':
                s_v = self.w_s_img(z_v)
                s_t = self.w_s_txt(z_t)
            elif self.w_share == 's':
                s_v = self.w_s(z_v)
                s_t = self.w_s(z_t)
        return s_v, m_v, r_v, s_t, m_t, r_t
    #def compose_s_m(self, s=None, m=None, stochastic=False, mod="none"):
        
    def compose(self, s, m=None, r=None, stochastic=False, mod="none"):
        l2_s = F.normalize(s, p=2, dim=1)
        if stochastic:
            std = 0.016**0.5
            noise_raw = torch.randn_like(s) * std
            if self.c_opt != 'none':
                _, noise = project_to_tangent(l2_s, noise_raw)
        if self.c_opt=="tt":
            if r is None and m is None:
                out = l2_s
            elif r is None and m is not None: #sm
                if self.c_m_opt=="cp":
                    rho, u = project_to_tangent(l2_s, m)
                    u_norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    theta_add = torch.atan2(u_norm, (1.0 + rho))
                    tangent_m = torch.sqrt(u_norm * theta_add.clamp_min(1e-8))
                else:
                    _, tangent_m = project_to_tangent(l2_s, m)
                if stochastic:
                    tangent_m+=noise
                geodesic_sm = exp_map(l2_s, tangent_m)
                out = F.normalize(geodesic_sm, p=2, dim=1)
                if self.c_m_opt=="bi":
                    out = slerp(out, F.normalize(s+m, p=2, dim=1), torch.tensor(0.5))
                if self.c_m_opt=="bi2":
                    out = slerp(out, F.normalize(s+tangent_m, p=2, dim=1), torch.tensor(0.5))
                elif self.c_m_opt=="ms":
                    out = self.MSC(l2_s, m)
            elif m is None and r is not None: #sr
                _, tangent_r = project_to_tangent(l2_s, r)
                if stochastic:
                    tangent_r+=noise
                geodesic_sr = exp_map(l2_s, tangent_r)
                out = F.normalize(geodesic_sr, p=2, dim=1)
            else: #smr
                _, tangent_m = project_to_tangent(l2_s, m)
                _, tangent_r = project_to_tangent(l2_s, r)
                if stochastic:
                    tangent_r+=noise
                geodesic_smr = exp_map(l2_s, tangent_m + tangent_r)
                out = F.normalize(geodesic_smr, p=2, dim=1)
        elif self.c_opt=="at":
            if r is None and m is None:
                out = l2_s
            elif r is None and m is not None: #sm
                _, tangent_m = project_to_tangent(l2_s, m)
                if stochastic:
                    tangent_m += noise
                geodesic_sm = exp_map(l2_s, tangent_m)
                out = F.normalize(geodesic_sm, p=2, dim=1)
            elif m is None and r is not None: #sr
                l2_r = F.normalize(r, p=2, dim=1)
                if mod == "img":
                    combined = self.alpha_img * l2_s + self.beta_img * l2_r # 0~1
                elif mod == "txt":
                    combined = self.alpha_txt * l2_s + self.beta_txt * l2_r # 0~1
                else:
                    combined = self.alpha * l2_s + self.beta * l2_r
                geodesic_sr = F.normalize(combined, dim=-1)
                if stochastic:
                    _, geodesic_sr = exp_map(geodesic_sr, project_to_tangent(geodesic_sr, noise_raw))
                out = F.normalize(geodesic_sr, p=2, dim=1)
            else: #smr
                l2_r = F.normalize(r, p=2, dim=1)
                if mod == "img":
                    combined = self.alpha_img * l2_s + self.beta_img * l2_r # 0~1
                elif mod == "txt":
                    combined = self.alpha_txt * l2_s + self.beta_txt * l2_r # 0~1
                else:
                    combined = self.alpha * l2_s + self.beta * l2_r
                geodesic_sr = F.normalize(combined, dim=-1)
                _, tangent_m = project_to_tangent(geodesic_sr, m)
                
                if stochastic:
                    _, tangent_noise = project_to_tangent(geodesic_sr, noise_raw)
                    tangent_m += tangent_noise
                geodesic_srm = exp_map(geodesic_sr, tangent_m)
                out = F.normalize(geodesic_srm, p=2, dim=1)
        elif self.c_opt=="st":
            if r is None and m is None:
                out = l2_s
            elif r is None and m is not None: #sm
                _, tangent_m = project_to_tangent(l2_s, m)
                if stochastic:
                    tangent_m += noise
                geodesic_sm = exp_map(l2_s, tangent_m)
                out = F.normalize(geodesic_sm, p=2, dim=1)
            elif m is None and r is not None: #sr
                l2_r = F.normalize(r, p=2, dim=1)
                if mod == "img":
                    t = torch.sigmoid(self.t_logit_img) # 0~1
                elif mod == "txt":
                    t = torch.sigmoid(self.t_logit_txt) # 0~1
                else:
                    t = torch.sigmoid(self.t_logit)
                geodesic_sr = slerp(l2_s, l2_r, t)
                
                if stochastic:
                    _, geodesic_sr = exp_map(geodesic_sr, project_to_tangent(geodesic_sr, noise_raw))
                out = F.normalize(geodesic_sr, p=2, dim=1)
            else: #smr
                l2_r = F.normalize(r, p=2, dim=1)
                if mod == "img":
                    t = torch.sigmoid(self.t_logit_img) # 0~1
                elif mod == "txt":
                    t = torch.sigmoid(self.t_logit_txt) # 0~1
                else:
                    t = torch.sigmoid(self.t_logit)
                geodesic_sr = slerp(s, r, t)
                _, tangent_m = project_to_tangent(geodesic_sr, m)
                
                if stochastic:
                    _, tangent_noise = project_to_tangent(geodesic_sr, noise_raw)
                    tangent_m += tangent_noise
                geodesic_srm = exp_map(geodesic_sr, tangent_m)
                out = F.normalize(geodesic_srm, p=2, dim=1)
        elif self.c_opt=="none":
            if m is None and r is None:
                out = l2_s
            elif r is None and m is not None: #sm
                if self.c_m_opt=="tma":
                    rho, m = project_to_tangent(l2_s, m)
                sm = l2_s + m
                if stochastic:
                    sm += noise_raw
                out = F.normalize(sm, p=2, dim=1)
            elif m is None and r is not None: #sr
                sr = l2_s + r
                if stochastic:
                    sr += noise_raw
                out = F.normalize(sr, p=2, dim=1)
            else: #smr
                smr = l2_s + m + r
                if stochastic:
                    smr += noise_raw
                out = F.normalize(smr, p=2, dim=1)
        return out
    
    def classify_modality(self, m):
        # m: (B, d)
        return self.mod_classifier(m)
    #def classify_semantic(self, s):
    #    return self.sem_classifier(s)
    def make_layer(self, layer_opt, bias_opt, init_opt):
        print("make_layer:", layer_opt, bias_opt, init_opt)
        if 'res' in layer_opt:
            layer = IdentityGatedLinear(self.dim, bias=bias_opt, type_opt = layer_opt)
        elif layer_opt == 'orth':
            layer = nn.Linear(self.dim, self.dim, bias=bias_opt)
            nn.init.eye_(layer.weight)
            if bias_opt:
                nn.init.zeros_(layer.bias)
        elif layer_opt == 'lin':
            layer =  nn.Linear(self.dim, self.dim, bias=bias_opt)
            if init_opt:
                nn.init.eye_(layer.weight)
                if bias_opt:
                    nn.init.zeros_(layer.bias)
        elif layer_opt == 'mlp':
            layer = nn.Sequential(nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt))
            if init_opt:
                for l in layer:
                    if isinstance(l, nn.Linear):
                        nn.init.eye_(l.weight)
                        if bias_opt:
                            nn.init.zeros_(l.bias)
        elif layer_opt == '5mlp':
            layer = nn.Sequential(nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt))
            if init_opt:
                for l in layer:
                    if isinstance(l, nn.Linear):
                        nn.init.eye_(l.weight)
                        if bias_opt:
                            nn.init.zeros_(l.bias)
        elif layer_opt == '7mlp':
            layer = nn.Sequential(nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt), nn.GELU(), nn.Linear(self.dim, self.dim, bias=bias_opt))
            if init_opt:
                for l in layer:
                    if isinstance(l, nn.Linear):
                        nn.init.eye_(l.weight)
                        if bias_opt:
                            nn.init.zeros_(l.bias)
        else:
            print("ERROR with wrong [[[layer_opt]]]")
            input()
        return layer

class IdentityGatedLinear(nn.Module):
    def __init__(self, dim, bias=False, init_gate=-4.0, type_opt = 'res2'):
        super().__init__()
        if type_opt == "res1":
            self.lin = nn.Linear(dim, dim, bias=bias)
            nn.init.zeros_(self.lin.weight)     # start Δ=0
            if bias:
                nn.init.zeros_(self.lin.bias)
        elif type_opt == "res2":
            self.lin = nn.Sequential(nn.Linear(dim, dim, bias=bias), nn.GELU(), nn.Linear(dim, dim, bias=bias), nn.GELU(), nn.Linear(dim, dim, bias=bias))
            for l in self.lin:
                if isinstance(l, nn.Linear):
                    nn.init.eye_(l.weight)
                    if bias:
                        nn.init.zeros_(l.bias)
        else:
            print("wrong type_opt in IdentityGatedLinear!!")
        
        
        self.gate_logit = nn.Parameter(torch.tensor(init_gate))  # sigmoid ≈ 0.018

    def forward(self, x):
        gate = torch.sigmoid(self.gate_logit)
        return x + gate * self.lin(x)