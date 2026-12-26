"""leray_xpred follow-up (DECISIONS L33): on the same pointwise constraint D u = 0, does the PCFM Gauss-Newton projection
(fm.constrained.gn_project, the solver of the C2 groups) give the Leray projection (fm.leray.leray_project)?

For a linear constraint one Gauss-Newton step solves the same minimum-norm problem as the Leray projection, so the two
should agree up to the linear solve. The full problem is too large for gn_project (it forms J and the dense m x m
matrix J J^T, m = 20 frames x |constraint region| per sample), so the check runs on small crops of single frames of the
real test TRUTH (no model): 32 x 32 windows around the cylinder and in the wake, region cropped and its 1-cell crop
border removed (both solvers then see exactly the same operator).

Variants (each per sample, window, scale raw / vr, free / wall):
  phys_eps0     gn_project on physical u, v (minimum-norm change in physical units, the Leray metric), eps = 0, 1 step
  phys_eps1e-6  same with eps = 1e-6 (the per-step regularisation of the pcfm sampler, P9)
  phys_vjp      same as phys_eps0 with jac = 'vjp' (the matrix-free J J^T assembly)
  norm_eps0     gn_project on normalized u, v (official target statistics), as the pcfm sampler would apply it to y_norm:
                minimum-norm change in normalized units, so u and v changes are weighted by 1 / std_u, 1 / std_v
  norm_final    the final projection setting of the samplers (newton_max_iter 20, newton_tol 1e-5, final_eps 0) on y_norm
Reference: leray_project on the same crop, float64, tol 1e-12.
Reported: max |difference| over the cells the projections may change (wall: outside the cylinder body; the body cells
are reported separately: Leray sets them to 0, gn_project leaves them unchanged), relative to max |Leray change|;
||h|| after; iterations; cond(J J^T); and, analytically, the size of the full problem.
  python scripts/leray_xpred_pcfm_equiv.py --geometry GEOM_real.npz --out OUT.json
"""
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.constrained import Constraint, gn_project, _Lin  # noqa: E402
from fm.leray import LerayGeometry, leray_project, div_op  # noqa: E402

DATA = "/work/b314513067/pi-lfm/data_v2.0.1"


class CropDiv(Constraint):
    """h(y) = D_f(u, v) on the region cells of one crop; y (1, 2, h, w) = (u, v) in units u = y * std + mean."""

    def __init__(self, region, fixed, dx, dy, s, mean, std):
        self.R, self.fx = region, fixed
        self.free = None if fixed is None else 1 - fixed
        self.dx, self.dy, self.s = dx, dy, s
        self.mean, self.std = mean, std
        self.idx = torch.nonzero(region.flatten() > 0).flatten()

    def uv(self, y):
        return y[:, 0] * self.std[0] + self.mean[0], y[:, 1] * self.std[1] + self.mean[1]

    def h(self, y, ctx):
        u, v = self.uv(y)
        d = div_op(u, v, self.R, self.dx, self.dy, self.s, self.free)
        return d.flatten(1)[:, self.idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--crop", type=int, default=32)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 19])
    a = ap.parse_args()
    dev = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    from pilfm.official_eval import Env
    env = Env(DATA, need_test=True)
    norm = env.normalizer(dev)
    mt = norm.mean_targets.flatten()[:2].double().to(dev)
    st = norm.std_targets.flatten()[:2].double().to(dev)
    ds = env.test
    G = LerayGeometry(a.geometry)
    picks, seen = [], set()
    for i, e in enumerate(ds._indices):
        if e["sim_id"] not in seen:
            seen.add(e["sim_id"]); picks.append(i)
        if len(picks) == a.n_samples:
            break
    c = a.crop
    rows, t0 = [], time.time()
    for i in picks:
        sid = ds._indices[i]["sim_id"]
        _, y = ds[i]
        y = torch.as_tensor(y)
        H, W = y.shape[1:3]
        body = G.m["body"][G._i([sid])][0]
        bi, bj = torch.nonzero(body).float().mean(0).round().long().tolist()
        wins = {"cylinder": (bi - c // 2, bj - c // 2), "wake": (bi - c // 2, bj + c)}
        for scale in ("raw", "vr"):
            for wall in (False, True):
                ctx = G.ctx([sid], dev, scale, wall)
                for wname, (i0, j0) in wins.items():
                    i0 = int(min(max(i0, 0), H - c)); j0 = int(min(max(j0, 0), W - c))
                    sl = (slice(None), slice(i0, i0 + c), slice(j0, j0 + c))
                    R = ctx["region"][sl].clone()
                    R[:, [0, -1], :] = 0; R[:, :, [0, -1]] = 0
                    fx = ctx["fixed"][sl].clone() if wall else None
                    for fr in a.frames:
                        u0 = y[fr, i0:i0 + c, j0:j0 + c, 0].to(dev, torch.float64)[None]
                        v0 = y[fr, i0:i0 + c, j0:j0 + c, 1].to(dev, torch.float64)[None]
                        up, vp, info = leray_project(u0, v0, R, ctx["dx"], ctx["dy"], ctx["s"], fx, tol=1e-12,
                                                     max_iter=20000, return_info=True)
                        keep = torch.ones_like(u0) if fx is None else 1 - fx.view_as(u0)
                        dL = torch.stack([up - u0, vp - v0]) * keep
                        scaleL = dL.abs().max().item()
                        row = {"sample": i, "sim_id": str(sid), "frame": fr, "scale": scale, "wall": wall,
                               "window": wname, "i0": i0, "j0": j0, "m": None,
                               "leray": {"cg_iters": int(info["iters"].max()), "max_abs_change": scaleL}}
                        phys = (torch.zeros(2, dtype=torch.float64, device=dev), torch.ones(2, dtype=torch.float64, device=dev))
                        for vname, (mean, std), kw in (
                                ("phys_eps0", phys, dict(iters=1, eps=0.0, jac="jacrev")),
                                ("phys_eps1e-6", phys, dict(iters=1, eps=1e-6, jac="jacrev")),
                                ("phys_vjp", phys, dict(iters=1, eps=0.0, jac="vjp")),
                                ("norm_eps0", (mt, st), dict(iters=1, eps=0.0, jac="jacrev")),
                                ("norm_final", (mt, st), dict(iters=20, eps=0.0, tol=1e-5, jac="jacrev"))):
                            con = CropDiv(R, fx, ctx["dx"], ctx["dy"], ctx["s"], mean, std)
                            row["m"] = int(con.idx.numel())
                            yin = torch.stack([(u0 - mean[0]) / std[0], (v0 - mean[1]) / std[1]], 1)
                            tt = time.time()
                            out = {}
                            try:
                                yp, pi = gn_project(yin, con, {"_": torch.zeros(1, 1, device=dev)}, return_info=True, **kw)
                                pu, pv = con.uv(yp)
                                dP = torch.stack([pu - u0, pv - v0])
                                out["max_abs_diff_vs_leray"] = ((dP - dL) * keep).abs().max().item()
                                out["rel_diff_vs_leray"] = out["max_abs_diff_vs_leray"] / scaleL
                                out["h_before"] = con.h(yin, None).norm().item()
                                out["h_after"] = con.h(yp, None).norm().item()
                                out["iters"] = int(pi["iters"].max())
                                out["finite"] = bool(torch.isfinite(yp).all())
                                if wall and bool((fx > 0).any()):  # crops without body cells (wake) have nothing to report
                                    b = fx.view_as(u0) > 0
                                    out["body_max_abs_input"] = torch.stack([u0, v0])[:, b].abs().max().item()
                                    out["body_max_abs_change_gn"] = dP[:, b].abs().max().item()
                                    out["body_max_abs_after_leray"] = torch.stack([up, vp])[:, b].abs().max().item()
                            except Exception as ex:  # report, do not patch (e.g. a singular J J^T with eps = 0)
                                out["error"] = f"{type(ex).__name__}: {ex}"[:300]
                            out["seconds"] = time.time() - tt
                            row[vname] = out
                        L = _Lin(CropDiv(R, fx, ctx["dx"], ctx["dy"], ctx["s"], *phys),
                                 torch.stack([u0, v0], 1), {"_": torch.zeros(1, 1, device=dev)}, "jacrev")
                        ev = torch.linalg.eigvalsh(L.JJt[0])
                        row["JJt_phys"] = {"eig_min": ev[0].item(), "eig_max": ev[-1].item(),
                                           "cond": (ev[-1] / ev[0]).item()}
                        rows.append(row)
                        print(json.dumps({k: row[k] for k in ("sample", "frame", "scale", "wall", "window", "m")}
                                         | {v: row[v].get("rel_diff_vs_leray", row[v].get("error"))
                                            for v in ("phys_eps0", "phys_eps1e-6", "phys_vjp", "norm_eps0", "norm_final")}),
                              flush=True)
    # size of the full problem (per sample, N_ar = 1): m = 20 frames x |region|, n = 20 x 3 channels x H x W
    full = {}
    for wall in (False, True):
        k = "omega_wall" if wall else "omega"
        cnt = G.m[k].flatten(1).sum(1).double()
        m = 20 * cnt
        n = 20 * 3 * G.m[k].shape[1] * G.m[k].shape[2]
        full["wall" if wall else "free"] = {
            "region_cells_median": float(cnt.median()), "m_median": float(m.median()), "n": int(n),
            "JJt_GiB_fp32_per_sample": float((m.median() ** 2 * 4) / 2 ** 30),
            "J_GiB_fp32_per_sample": float(m.median() * n * 4 / 2 ** 30),
            "per_frame_block_JJt_GiB_fp32": float((cnt.median() ** 2 * 4) / 2 ** 30)}
    summ = {}
    for v in ("phys_eps0", "phys_eps1e-6", "phys_vjp", "norm_eps0", "norm_final"):
        ok = [r[v] for r in rows if "error" not in r[v]]
        summ[v] = {"n": len(rows), "n_error": len(rows) - len(ok),
                   "rel_diff_max": max((o["rel_diff_vs_leray"] for o in ok), default=None),
                   "rel_diff_median": float(np.median([o["rel_diff_vs_leray"] for o in ok])) if ok else None,
                   "h_after_max": max((o["h_after"] for o in ok), default=None),
                   "iters_max": max((o["iters"] for o in ok), default=None)}
    res = {"std_targets_uv": st.tolist(), "mean_targets_uv": mt.tolist(), "crop": c, "frames": a.frames,
           "picks": picks, "summary": summ, "full_problem": full,
           "cond_JJt_phys_max": max(r["JJt_phys"]["cond"] for r in rows), "rows": rows,
           "seconds": time.time() - t0}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("summary", "full_problem", "cond_JJt_phys_max", "std_targets_uv")}, indent=1))


if __name__ == "__main__":
    main()
