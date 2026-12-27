"""pcfm_followup Step 2.4 (docs/pcfm_xpred/TASK_2026-12-27_pcfm-followup.md). GPU job; no trained model is called.

  python fm/tests/test_pcfm_followup.py --out OUT.json [--only f1 ...]

 f1 project_from: 0 == the default A2 / A2' (bitwise), 1 == final_only (bitwise), 0.45 projects exactly at t >= 0.45, rejected for
    the other modes; init and implied retreat
 f2 modes (H2): synthetic Gaussian data with known modes and the exact denoiser, through constrained_sample and mode_record: mean
    r_pred of 20 repeats (K = 128, first split) against the ratio computed from the true modes, N = 5, 20, 100, within 5 %; the
    measured spreads against the scalar model
 f3 div-target (H5) on real val: Q is an orthogonal projection, |Q(Qw) - Qw| / |Qw| and <Qw, w - Qw>; formula (2) per sample for
    every reference field; f = 0 on the truth == leray_project; the fit (normal equations) == lstsq
"""
import argparse, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fm.build import XPredVelocity  # noqa: E402
from fm.constrained import constrained_sample  # noqa: E402
from fm.tests import test_constrained as tc  # noqa: E402
from scripts import pcfm_followup_val as fv  # noqa: E402

dev = "cuda:0"
GEOM = "/work/b314513067/pi-lfm/results/fm/2026-11-22_leray-xpred/S1_leray-impl/leray-geometry_real_clft-phase1.npz"


def f1():
    m, cond, _, con, ctx, shape, g = tc._setup()
    out = {}
    for r in ("init", "implied"):
        f = lambda mode="pcfm", **k: constrained_sample(m, cond, shape, 20, con, ctx, mode, generator=g(), retreat=r, newton_tol=1e-5, newton_max_iter=20, **k)
        out[f"{r}_0_bitwise_default"] = bool(torch.equal(f(), f(project_from=0.0)))
        out[f"{r}_1_bitwise_final_only"] = bool(torch.equal(f("final_only"), f(project_from=1.0)))
        out[f"{r}_default_differs_from_final_only"] = not bool(torch.equal(f(), f("final_only")))
        for p, first in ((0.25, 5), (0.45, 9), (0.70, 14)):
            hit = []
            f(project_from=p, probe=lambda i, t, y, a, b: hit.append(not torch.equal(a, b)))
            out[f"{r}_{p}_projects_from_step_{first}"] = hit[:20] == [i >= first for i in range(20)]
    try:
        constrained_sample(m, cond, shape, 20, con, ctx, "final_only", generator=g(), newton_tol=1e-5, newton_max_iter=20, project_from=0.5)
        out["rejected_for_other_modes"] = False
    except ValueError:
        out["rejected_for_other_modes"] = True
    out["pass"] = all(out.values())
    return out


class Exact(torch.nn.Module):
    """Exact denoiser of N(mu, diag(s^2)): E[x | y_t] = mu + K(t) (y - t mu); s = 0 outside the modes."""

    def __init__(self, mu, s2):
        super().__init__()
        self.mu, self.s2 = mu, s2

    def forward(self, y, t, cond):
        t = float(t[0])
        return self.mu + t * self.s2 / (t * t * self.s2 + (1 - t) ** 2) * (y - t * self.mu)


def f2(repeats=20, K=128):
    T, C, H, W = tc.T, tc.C, tc.H, tc.W
    uv = torch.zeros(T, C, H, W, dtype=torch.bool); uv[:, :2] = True
    cells = uv.flatten().nonzero()[:, 0]
    out, Ns = {}, (5, 20, 100)
    cond = torch.zeros(K, 1, 1, 1, device=dev)
    for name, s in (("20 modes, s = 2", np.full(20, 2.0)), ("2000 modes, s = 0.5", np.full(2000, 0.5)), ("400 modes, 6 k^-0.7", 6 * np.arange(1, 401) ** -0.7)):
        P, phi, M, S = [], [], [], []
        for j in range(repeats):
            g = torch.Generator().manual_seed(100 + j)
            where = cells[torch.randperm(len(cells), generator=g)[:len(s)]]
            s2 = torch.zeros(T * C * H * W); s2[where] = torch.as_tensor(s ** 2, dtype=torch.float32)
            net = Exact(torch.randn(T * C, H, W, generator=g).to(dev), s2.view(T * C, H, W).to(dev))
            model, X = XPredVelocity(net, 0.05).to(dev), {}
            for N in fv.MODE_N:
                for m, r in (("A0u", "implied"), ("A1", "init")):
                    if j and (m, N) != ("A0u", 100):  # the prediction needs A0u at N = 100 only
                        X[m, N] = X["A0u", 100] if ("A0u", 100) in X else torch.zeros(K, 1, device=dev)
                        continue
                    X[m, N] = fv.uv_flat(constrained_sample(model, cond, (K, T * C, H, W), N, None, None, "interp", retreat=r, allow_below_floor=True,
                                                            generator=torch.Generator(device=dev).manual_seed(j)))
            rec = fv.mode_record({k: v for k, v in X.items()} if j == 0 else {(m, N): X["A0u", 100] for m in ("A0u", "A1") for N in fv.MODE_N}, 1)
            if j == 0:
                M, S = rec["var_A1"], rec["var_A0u"]
            q = [fv.pred_sums(rec[f"s2_K{K}"][0], rec[f"tot_K{K}"][0], N) for N in Ns]
            P.append([np.sqrt(v[0] / v[1]) for v in q]); phi.append(rec[f"s2_K{K}"][0].sum() / rec[f"tot_K{K}"][0])
        V = fv.split_modes(X["A0u", 100], *fv.half_splits(K, 1)[0])[0]; keep = V.norm(dim=0) > 0  # last repeat
        eye = (V[:, keep].T @ V[:, keep] - torch.eye(int(keep.sum()), device=dev, dtype=V.dtype)).abs().max()
        true = {N: fv.scalar_spread(s, N) for N in fv.MODE_N}
        r = np.array([np.sqrt((true[N][0] ** 2).sum() / (true[N][1] ** 2).sum()) for N in Ns])
        got = np.mean(P, 0)
        out[name] = {"N": Ns, "r_true": r.tolist(), "r_pred_mean": got.tolist(), "relative_difference": (got / r - 1).tolist(), "r_pred_sd": np.std(P, 0).tolist(),
                     "phi_mean": float(np.mean(phi)), "phi_max": float(np.max(phi)), "n_directions": int(keep.sum()), "orthonormality_error": float(eye),
                     "sampler_spread_over_scalar_model_A1": [float(np.sqrt(M[i] / (true[N][0] ** 2).sum())) for i, N in enumerate(fv.MODE_N)],
                     "sampler_spread_over_scalar_model_A0u": [float(np.sqrt(S[i] / (true[N][1] ** 2).sum())) for i, N in enumerate(fv.MODE_N)]}
    out["max_abs_relative_difference"] = max(abs(d) for v in out.values() if isinstance(v, dict) for d in v["relative_difference"])
    out["pass"] = out["max_abs_relative_difference"] < 0.05 and all(v["phi_max"] <= 1 + 1e-9 and v["orthonormality_error"] < 1e-8 for v in out.values() if isinstance(v, dict))
    return out


def f3():
    from fm.leray import LerayGeometry, leray_project
    xn, yn, sids, norm = tc.val_batch()
    B = 8
    x, y = norm.postprocess(xn, yn)
    x, y = x[:B, ..., :2].double(), y[:B, ..., :2].double()
    geo, out = LerayGeometry(GEOM), {}
    g = torch.Generator(device=dev).manual_seed(3)
    pred = y + 0.05 * y.std() * torch.randn(y.shape, device=dev, dtype=torch.float64, generator=g)  # a wrong "prediction"
    dot = lambda p, q: (p * q).flatten(1).sum(1)
    n = lambda q: q.flatten(1).norm(dim=1)
    for sc in ("raw", "vr"):
        c = geo.ctx(sids[:B], dev, sc)
        qy, qp, ql, qm = (fv.q_part(w, c) for w in (y, pred, x[:, -1:], x.mean(1, keepdim=True)))
        idem = max(float((n(fv.q_part(q, c) - q) / n(q)).max()) for q in (qy, qp, ql))
        orth = max(float((dot(q, w - q).abs() / (n(q) * n(w - q))).max()) for q, w in ((qy, y), (qp, pred)))
        A, r = fv.fit_normal(ql, qm, qy); coef = torch.linalg.solve(A, r)
        L = torch.stack([ql[:, 0].flatten(), qm[:, 0].flatten()], 1)
        ref = torch.stack([torch.linalg.lstsq(L, qy[:, k].flatten()[:, None]).solution[:, 0] for k in range(y.shape[1])])
        o = fv.div_batch(pred, y, qp, qy, fv.apply_refs(ql, qm, coef.cpu().numpy()))
        up, vp = leray_project(y[..., 0], y[..., 1], c["region"], c["dx"], c["dy"], c["s"])
        direct = torch.stack([up, vp], -1)
        zero = y - qy + fv.apply_refs(ql, qm, coef.cpu().numpy())["f0"]  # formula (1) with x = y, f = 0
        self0 = fv.div_batch(y, y, qy, qy, {"f0": torch.zeros_like(qy)})["rel_f0"]
        out[sc] = {"Q_idempotent_max": idem, "Q_orthogonal_max_cos": orth, "formula2_max_rel_diff": {k[6:]: float(v.max()) for k, v in o.items() if k.startswith("check_")},
                   "fit_vs_lstsq_max": float((coef - ref).abs().max()), "f0_on_truth_vs_leray_project_max_abs": float((zero - direct).abs().max()),
                   "f0_on_truth_rel_l2_diff": float((self0 - n(direct - y) / n(y)).abs().max()), "rel_l2_of_projected_truth": float(self0.mean())}
    out["pass"] = all(v["Q_idempotent_max"] < 1e-8 and v["Q_orthogonal_max_cos"] < 1e-8 and max(v["formula2_max_rel_diff"].values()) < 1e-8
                      and v["fit_vs_lstsq_max"] < 1e-8 and v["f0_on_truth_vs_leray_project_max_abs"] < 1e-10 for v in out.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    for name, f in (("f1_project_from", f1), ("f2_modes_synthetic", f2), ("f3_div_target", f3)):
        if not a.only or any(name.startswith(p) for p in a.only):
            tc.run(name, f)
    json.dump(tc.R, open(a.out, "w"), indent=1)
    bad = [k for k, v in tc.R.items() if isinstance(v, dict) and not v.get("pass")]
    print("not passed:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
