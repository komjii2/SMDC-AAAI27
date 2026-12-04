import time
import torch
import torch.nn as nn
from line_profiler import LineProfiler

def project_to_tangent(x: torch.Tensor, m: torch.Tensor, eps: float = 1e-8):
    """
    x: (B, D) point on unit sphere
    m: (B, D) ambient vector
    Returns:
        x_normalized: (B, D)
        u: (B, D) tangent component of m at x, satisfying x^T u = 0
    """
    x_norm = x / (x.norm(dim=-1, keepdim=True) + eps)
    # u = m - <x, m> x
    inner = (x_norm * m).sum(dim=-1, keepdim=True)
    u = m - inner * x_norm
    return x_norm, u


def exp_map(x: torch.Tensor, v: torch.Tensor, eps: float = 1e-8):
    """
    Exponential map on unit sphere at x with tangent vector v.
    Exp_x(v) = cos(||v||) x + sin(||v||) v / ||v||
    """
    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(eps)
    cos_part = torch.cos(v_norm) * x
    sin_part = torch.sin(v_norm) * (v / v_norm)
    return cos_part + sin_part


class MultiStepReprojectComposer(nn.Module):
    def __init__(
        self,
        steps: int = 8,
        tau: float = 1.0,
        eps: float = 1e-8,
        clamp_step: float | None = None,
    ):
        super().__init__()
        assert steps >= 1
        self.steps = steps
        self.tau = tau
        self.eps = eps
        self.clamp_step = clamp_step

    def _one_step(self, x: torch.Tensor, m: torch.Tensor, dt: float) -> torch.Tensor:
        _, u = project_to_tangent(x, m)
        v = dt * u

        if self.clamp_step is not None:
            v_norm = v.norm(dim=-1, keepdim=True).clamp_min(self.eps)
            maxn = float(self.clamp_step)
            scale = torch.clamp(maxn / v_norm, max=1.0)
            v = v * scale

        return exp_map(x, v)

    def forward(self, s: torch.Tensor, m: torch.Tensor, return_traj: bool = False):
        x = s
        dt = self.tau / float(self.steps)
        for _ in range(self.steps):
            x = self._one_step(x, m, dt)
        return x


# ============================================================
# Timing utilities
# ============================================================

def time_with_cuda_events(fn, *args, n_warmup=10, n_runs=100, **kwargs):
    """
    Measure GPU time using torch.cuda.Event (most accurate for GPU ops).
    Returns mean and std in milliseconds.
    """
    # Warmup
    for _ in range(n_warmup):
        _ = fn(*args, **kwargs)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(n_runs):
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)

        start_evt.record()
        _ = fn(*args, **kwargs)
        end_evt.record()
        torch.cuda.synchronize()

        times_ms.append(start_evt.elapsed_time(end_evt))

    times_tensor = torch.tensor(times_ms)
    return times_tensor.mean().item(), times_tensor.std().item()


def main():
    # Setup
    assert torch.cuda.is_available(), "GPU required"
    device = torch.device("cuda")
    torch.manual_seed(42)

    # Configuration matching paper setup
    BATCH_SIZE = 2048
    DIM = 768
    K_VALUES = [1, 2, 4, 8, 12, 16, 32]
    DTYPE = torch.float32  # change to float16 if you want mixed precision

    print("=" * 70)
    print(f"MTC Latency Profiling")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Dimension:  {DIM}")
    print(f"  Device:     {torch.cuda.get_device_name(0)}")
    print(f"  Dtype:      {DTYPE}")
    print("=" * 70)

    # Generate dummy data
    # s: unit vectors on hypersphere
    # m: ambient modality bias
    s = torch.randn(BATCH_SIZE, DIM, device=device, dtype=DTYPE)
    s = s / s.norm(dim=-1, keepdim=True)
    m = torch.randn(BATCH_SIZE, DIM, device=device, dtype=DTYPE) * 0.1  # small bias

    print("\n[1] End-to-end latency per K (CUDA Event timing)")
    print("-" * 70)
    print(f"{'K':>4} | {'Mean (ms)':>12} | {'Std (ms)':>10} | {'Per-step (ms)':>14}")
    print("-" * 70)

    results = {}
    for K in K_VALUES:
        mtc = MultiStepReprojectComposer(steps=K, tau=1.0).to(device)
        mtc.eval()

        with torch.no_grad():
            mean_ms, std_ms = time_with_cuda_events(
                mtc.forward, s, m,
                n_warmup=20, n_runs=200
            )

        per_step_ms = mean_ms / K
        results[K] = (mean_ms, std_ms, per_step_ms)
        print(f"{K:>4} | {mean_ms:>12.4f} | {std_ms:>10.4f} | {per_step_ms:>14.4f}")

    print("\n[2] Line-by-line profiling (single forward at K=8)")
    print("-" * 70)

    K_FOR_LINE_PROF = 8
    mtc = MultiStepReprojectComposer(steps=K_FOR_LINE_PROF, tau=1.0).to(device)
    mtc.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(20):
            _ = mtc(s, m)
    torch.cuda.synchronize()

    def synced_forward(s, m):
        out = mtc(s, m)
        torch.cuda.synchronize()  
        return out

    class SyncedMTC(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def _synced_one_step(self, x, m, dt):
            out = self.base._one_step(x, m, dt)
            torch.cuda.synchronize()
            return out

        def forward(self, s, m):
            x = s
            dt = self.base.tau / float(self.base.steps)
            for _ in range(self.base.steps):
                x = self._synced_one_step(x, m, dt)
            torch.cuda.synchronize()
            return x

    synced_mtc = SyncedMTC(mtc)

    profiler = LineProfiler()
    profiler.add_function(synced_mtc.forward)
    profiler.add_function(synced_mtc._synced_one_step)
    profiler.add_function(mtc._one_step)
    profiler.add_function(project_to_tangent)
    profiler.add_function(exp_map)

    # Run with profiler
    with torch.no_grad():
        wrapped = profiler(synced_mtc.forward)
        for _ in range(50):
            _ = wrapped(s, m)

    profiler.print_stats()

    print("\n[3] PyTorch profiler (K=8, kernel-level breakdown)")
    print("-" * 70)

    mtc = MultiStepReprojectComposer(steps=8, tau=1.0).to(device)
    mtc.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(20):
            _ = mtc(s, m)
    torch.cuda.synchronize()

    with torch.no_grad():
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
        ) as prof:
            for _ in range(50):
                _ = mtc(s, m)
            torch.cuda.synchronize()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))

    print("\n[4] Summary table for rebuttal")
    print("-" * 70)
    print(f"{'K':>4} | {'Latency (ms)':>14} | {'Throughput (samples/sec)':>26}")
    print("-" * 70)
    for K, (mean_ms, _, _) in results.items():
        throughput = BATCH_SIZE / (mean_ms / 1000.0)
        print(f"{K:>4} | {mean_ms:>14.4f} | {throughput:>26,.0f}")

    print("\nDone.")


if __name__ == "__main__":
    main()