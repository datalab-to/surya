"""Time DecodeLinear against cuBLAS (torch F.linear) on Surya 2.5's decode GEMMs.

Prints µs per call and weight GB/s per shape and batch size, and the sum over one
decode step (18 GDN layers, 6 full-attention layers, 24 MLPs, the LM head). Rows above 64
run as calls of at most 64 (the engine's way); cuBLAS gets all rows in one call.
The LM head: our argmax head (no logits written), and the logits + argmax_logprob path.

usage: python bench_decode_gemm.py [--rows 1 8 16 32 64 128] [--reps 50]
"""

import argparse

import torch
import torch.nn.functional as F

import surya_cuda

# name, N, K, uses per decode step (the merged GDN in_proj qkv | z | b | a: 8,224 rows padded to 8,320)
SHAPES = [
    ("gdn qkvzba", 8320, 1024, 18),
    ("gdn out", 1024, 2048, 18),
    ("attn qkv", 5120, 1024, 6),
    ("attn o", 1024, 2048, 6),
    ("mlp gate_up", 7168, 1024, 24),
    ("mlp down", 1024, 3584, 24),
    ("lm head", 88526, 1024, 1),
]


def rows_of(fn, x, out):
    """fn on row blocks of at most 64 (DecodeLinear's limit), into out."""
    for i in range(0, x.shape[0], 64):
        fn(x[i : i + 64], out[i : i + 64])


def time_us(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8, 16, 32, 64, 128])
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--autotune", action="store_true", help="autotune each layer's plan first (autotune_plans)")
    a = ap.parse_args()
    torch.manual_seed(0)
    step = {m: [0.0, 0.0, 0.0, 0.0, 0.0] for m in a.rows}
    print(f"{'shape':12s} {'N':>6s} {'K':>5s} {'M':>3s} {'plan':>8s} {'cuBLAS us':>9s} {'ours us':>8s} "
          f"{'cuBLAS GB/s':>11s} {'ours GB/s':>9s} {'x':>5s} {'fp8 us':>7s} {'fp4 us':>7s} {'int4 us':>7s} {'int8 us':>7s}")
    for name, n, k, uses in SHAPES:
        w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
        if name == "lm head":
            head = surya_cuda.LMHead(w)
            gb = head.n * k * 2 / 1e9
            for m in a.rows:
                x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
                t_ref = time_us(lambda: F.linear(x, w).argmax(dim=-1), a.reps)
                t_am = time_us(lambda: [head(x[i : i + 64]) for i in range(0, m, 64)], a.reps)
                t_lp = time_us(lambda: [head.pick_logprob(x[i : i + 64]) for i in range(0, m, 64)], a.reps)
                for j in range(5):
                    step[m][j] += t_ref if j == 0 else t_am
                print(f"{name:12s} {head.n:6d} {k:5d} {m:3d} {'argmax':>8s} {t_ref:9.1f} {t_am:8.1f} "
                      f"{gb / t_ref * 1e6:11.0f} {gb / t_am * 1e6:9.0f} {t_ref / t_am:5.2f}   "
                      f"logits + argmax_logprob {t_lp:7.1f} us")
            del w, head
            torch.cuda.empty_cache()
            continue
        lin = surya_cuda.DecodeLinear(w)
        lin8 = surya_cuda.DecodeLinearFP8(w) if n % 32 == 0 and name != "lm head" else None
        lin4 = surya_cuda.DecodeLinearFP4(w) if n % 64 == 0 and name != "lm head" else None
        lini4 = surya_cuda.DecodeLinearINT4(w) if n % 64 == 0 and name != "lm head" else None
        lini8 = surya_cuda.DecodeLinearINT8(w) if n % 32 == 0 and k % 256 == 0 and name != "lm head" else None
        if a.autotune and name != "lm head":
            surya_cuda.autotune_plans([x for x in (lin, lin8, lin4, lini4, lini8) if x is not None])
        gb = n * k * 2 / 1e9
        for m in a.rows:
            x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
            out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
            t_ref = time_us(lambda: F.linear(x, w), a.reps)
            t_ours = time_us(lambda: rows_of(lin, x, out), a.reps)
            t_fp8 = time_us(lambda: rows_of(lin8, x, out), a.reps) if lin8 is not None else float("nan")
            t_fp4 = time_us(lambda: rows_of(lin4, x, out), a.reps) if lin4 is not None else float("nan")
            t_i4 = time_us(lambda: rows_of(lini4, x, out), a.reps) if lini4 is not None else float("nan")
            t_i8 = time_us(lambda: rows_of(lini8, x, out), a.reps) if lini8 is not None else float("nan")
            step[m][2] += uses * (t_fp8 if lin8 is not None else t_ours)  # LM head stays BF16
            step[m][3] += uses * (t_fp4 if lin4 is not None else t_ours)
            step[m][4] += uses * (t_i8 if lini8 is not None else t_ours)
            step[m][0] += uses * t_ref
            step[m][1] += uses * t_ours
            print(f"{name:12s} {n:6d} {k:5d} {m:3d} {str(lin.plan):>8s} {t_ref:9.1f} {t_ours:8.1f} "
                  f"{gb / t_ref * 1e6:11.0f} {gb / t_ours * 1e6:9.0f} {t_ref / t_ours:5.2f} {t_fp8:7.1f} {t_fp4:7.1f} {t_i4:7.1f} {t_i8:7.1f}")
        del w, lin, lin8, lin4, lini4, lini8
        torch.cuda.empty_cache()
    print("one decode step, all GEMMs (ms):")
    for m in a.rows:
        print(f"  M={m:2d}: cuBLAS {step[m][0] / 1e3:6.2f}  ours {step[m][1] / 1e3:6.2f}  "
              f"({step[m][0] / step[m][1]:.2f}x)  ours, FP8 weights (LM head BF16) "
              f"{step[m][2] / 1e3:6.2f} ({step[m][0] / step[m][2]:.2f}x)  MXFP4 {step[m][3] / 1e3:6.2f} "
              f"({step[m][0] / step[m][3]:.2f}x)  INT8 {step[m][4] / 1e3:6.2f} ({step[m][0] / step[m][4]:.2f}x)")


if __name__ == "__main__":
    main()
