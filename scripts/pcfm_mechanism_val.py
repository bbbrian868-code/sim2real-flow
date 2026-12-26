"""pcfm_mechanism (docs/pcfm_xpred/TASK_2026-12-27_pcfm-mechanism.md), E1 and E2 on the real VAL subset (never test). GPU job.

  python scripts/pcfm_mechanism_val.py steps     --run R6 --omega OMEGA.npz --out-dir DIR [--configs A0u:20 A1:20 ...]
  python scripts/pcfm_mechanism_val.py direction --run R6 R6num --omega OMEGA.npz --out-dir DIR [--modes A2p A3p]

Data: every --stride-th val sample (9 -> 536, the indices of fm.train_fm.val_subset_batches); --n-max keeps the first ones
(checks only). EMA weights of --ckpt, fp32, Euler grid. Noise: one generator seeded with --seed per configuration, drawn in
batch order, then trajectory k < K, one draw per sample; the noise does not depend on the sampler or on N, so every
configuration starts from the same y0. Constraint C2 with the per-sample target tau = div_rel of the last input frame (P19).

steps (E1). Configurations LABEL:N with LABEL
  A0u  interp, implied-noise retreat, true 1 - t (allow_below_floor)       A1  interp, initial-noise retreat
  A0   euler_sample (denominator clipped at t_clip), only to measure the effect of the clipping at N > 20
Per sample, physical units, channels u and v, V = pixel mean of the unbiased variance over the K draws, M = MSE of the K mean,
S = pixel mean of the squared target. Then, with means over samples,
  sigma = sqrt(mean(V / S)),  b2 = mean((M - V / K) / S),  b = sqrt(b2) (b2 < 0 is reported as it is, b is then empty),
  r(N) = sigma_A1 / sigma_A0u.
Also Rel L2 of draw 0 (single), of all draws (mean of the K values) and of the K mean, fair CRPS, div_rel of draw 0 (median
over frames). Files: raw/steps_<LABEL>_N<N>.npz (per sample), e1_steps.csv, fig1_*.png, fig2_*.png.

direction (E2). A2p = pcfm, A3p = final_only, both implied-noise retreat, N = --steps. fm.constrained's probe gives, for every
step of A2p and for the final projection of both, the field x before and after the projection. In normalized space on u and v
(the projection does not touch p: the constraint does not depend on it), delta = x_after - x, e = y1 - x, J at x:
  delta/e = |delta| / |e|,  cos = <delta, e> / (|delta| |e|),  margin = cos - |delta| / (2 |e|)  (> 0: this projection lowers
  the error),  rho = |P_J e| / |e| with P_J = J^T (J J^T)^-1 J (for one projection the error cannot fall below
  sqrt(1 - rho^2) |e|; for the final projection, which may iterate, this is an approximation),  change = |x_t - x_{t-1/N}| /
  |x_t| of the raw network output,  h before / after,  range_res = |delta - P_J delta| / |delta| (check).
Draws with delta = 0 have no cos; they are left out of cos and margin and counted. Final projection: also the Rel L2 in physical
units before and after, per draw. Files: raw/direction_<model>_<mode>.npz, e2_direction.csv, fig3_*.png, fig4_*.png.

Confidence intervals: 95 % percentile bootstrap with --boot resamples of whole trajectories (sim_id), the same resamples for
every quantity, so differences and ratios are paired. Existing raw files are not recomputed: a call whose raw files all exist
only rebuilds the CSV and the figures (no GPU needed). --no-summary writes the raw files only (for runs split over jobs).
"""
import argparse, csv, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

T_OUT, C, H, W = 20, 3, 64, 128
E1_CONFIGS = [f"{m}:{n}" for n in (5, 10, 20, 50, 100) for m in ("A0u", "A1")] + ["A0:50", "A0:100"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
BLUE, ORANGE, GREEN, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"


# ---------------------------------------------------------------------------------------------------------- shared
class ValSubset:
    """Batches of the val subset with everything the samplers and the statistics need."""

    def __init__(self, a, device):
        from pilfm.official_eval import Env
        from fm.constrained import DivGeometry, DivRelConstraint
        from fm.wrapper import fold
        env = Env(a.data_root, need_test=False, need_val=True)
        idx = list(range(0, len(env.val), a.stride))[:a.n_max]
        self.sim_ids = [str(env.val._indices[i]["sim_id"]) for i in idx]
        self.idx = np.array(idx)
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(env.val, idx), batch_size=a.batch_size, shuffle=False,
                                             num_workers=env.num_workers)
        self.norm = env.normalizer(device)
        geo = DivGeometry(a.omega)
        self.con = DivRelConstraint.from_normalizer(self.norm, None)
        self.batches, i0 = [], 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            sids = self.sim_ids[i0:i0 + len(x)]; i0 += len(x)
            ctx = geo.ctx(sids, device)
            ctx["tau"] = DivRelConstraint.tau_last_input(x, ctx)
            xn, yn = self.norm.preprocess(x, y)
            _, yp = self.norm.postprocess(xn, yn)
            self.batches.append(dict(xn=xn, cond=fold(xn), y1=fold(yn), yp=yp[..., :2].double(), ctx=ctx,
                                     shape=(len(x), T_OUT * C, H, W)))

    def phys(self, b, y):
        """normalized (B, T*C, H, W) -> physical (B, T, H, W, 2) fp64, u and v."""
        from fm.wrapper import unfold
        _, p = self.norm.postprocess(b["xn"], unfold(y.float(), T_OUT, C))
        return p[..., :2].double()


def load_xpred(run, ckpt, device):
    from fm.build import XPredVelocity
    from scripts.eval_prob import load_run
    model, objective, st, _ = load_run(run, ckpt, device)
    if objective != "fm" or not isinstance(model, XPredVelocity):
        sys.exit(f"needs an x-pred FM run (objective {objective}, model {type(model).__name__})")
    return model, int(st["step"])


def frames_div_rel(f, ctx):
    """physical (B, T, H, W, 2) fp64 -> (B, T) div_rel (D32)."""
    from fm.constrained import masked_div_rel
    return masked_div_rel(f[..., 0], f[..., 1], ctx["dx"].double(), ctx["dy"].double(), ctx["omega"].double())


def rel_l2(p, t):
    return (p - t).flatten(1).norm(dim=1) / t.flatten(1).norm(dim=1)


def save_npz(path, **kw):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", **{k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k, v in kw.items()})
    os.replace(path + ".tmp.npz", path)


class Boot:
    """Cluster bootstrap over sim_id. mean(v) -> (point, replicates) of the mean over the samples (rows) of v; v (N,) or
    (N, K): the K draws of a sample stay together. NaN entries are left out (cos when delta = 0)."""

    def __init__(self, sim_ids, n_boot, seed=0):
        self.u, self.inv = np.unique(np.asarray(sim_ids), return_inverse=True)
        n = len(self.u)
        self.w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)

    def mean(self, v):
        v = np.asarray(v, np.float64); v = v.reshape(len(v), -1); ok = np.isfinite(v)
        s = np.bincount(self.inv, np.where(ok, v, 0).sum(1), len(self.u)); c = np.bincount(self.inv, ok.sum(1), len(self.u))
        if c.sum() == 0:
            return np.nan, np.full(len(self.w), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s.sum() / c.sum(), (self.w @ s) / (self.w @ c)


def ci(rep):
    rep = rep[np.isfinite(rep)]
    return (float(np.quantile(rep, .025)), float(np.quantile(rep, .975))) if len(rep) else (np.nan, np.nan)


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(r.get(k), float) and not np.isfinite(r[k]) else r.get(k, "")) for k in cols})


def style(ax):
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


# ---------------------------------------------------------------------------------------------------------- E1
def steps_file(out, cfg):
    m, n = cfg.split(":")
    return os.path.join(out, "raw", f"steps_{m}_N{n}.npz")


@torch.no_grad()
def run_steps(a, cfgs, device):
    from fm.constrained import constrained_sample
    from fm.paths import euler_sample
    from scripts.eval_prob import sorted_pair_sum
    data = ValSubset(a, device)
    model, step = load_xpred(a.run[0], a.ckpt, device)
    K = a.K
    for cfg in cfgs:
        m, n = cfg.split(":"); n = int(n)
        g = torch.Generator(device=device).manual_seed(a.seed)
        rec, t0 = {}, time.time()
        for b in data.batches:
            S = []
            for _ in range(K):
                if m == "A0":
                    y = euler_sample(model, b["cond"], b["shape"], n, generator=g)
                else:
                    y = constrained_sample(model, b["cond"], b["shape"], n, None, None, "interp", generator=g,
                                           retreat={"A0u": "implied", "A1": "init"}[m], allow_below_floor=(m == "A0u"))
                S.append(data.phys(b, y))
            S = torch.stack(S); t = b["yp"]; km = S.mean(0)
            pm = lambda q: q.flatten(1).mean(1)
            out = dict(V=pm(S.var(0, unbiased=True)), M=pm((km - t) ** 2), S=pm(t ** 2),
                       rel_draws=torch.stack([rel_l2(s, t) for s in S], 1), rel_kmean=rel_l2(km, t),
                       crps=pm((S - t).abs().mean(0) - sorted_pair_sum(S) / (2 * K * (K - 1))),
                       div_single=frames_div_rel(S[0], b["ctx"]), div_target=frames_div_rel(t, b["ctx"]), tau=b["ctx"]["tau"])
            for k, v in out.items():
                rec.setdefault(k, []).append(v.cpu())
        rec = {k: torch.cat(v) for k, v in rec.items()}
        bad = int((~torch.isfinite(rec["rel_draws"])).sum())
        save_npz(steps_file(a.out_dir, cfg), **rec, sim_id=np.array(data.sim_ids), val_index=data.idx, K=K, N=n,
                 seed=a.seed, ckpt_step=step, run=a.run[0], n_nonfinite=bad, seconds=time.time() - t0)
        print(f"{cfg} rel single {float(rec['rel_draws'][:, 0].mean()):.5f} kmean {float(rec['rel_kmean'].mean()):.5f} "
              f"sigma {float((rec['V'] / rec['S']).mean().sqrt()):.5f} nonfinite {bad} ({time.time() - t0:.0f}s)", flush=True)


def summarize_steps(a, cfgs):
    Z = {c: np.load(steps_file(a.out_dir, c)) for c in cfgs}
    z0 = Z[cfgs[0]]
    for c, z in Z.items():
        assert np.array_equal(z["val_index"], z0["val_index"]) and int(z["K"]) == int(z0["K"]) and int(z["seed"]) == int(z0["seed"]), c
    boot = Boot(z0["sim_id"], a.boot)
    root = lambda v: np.sqrt(np.where(v >= 0, v, np.nan))
    Q, rows = {}, []
    cols = ["kind", "method", "N", "quantity", "value", "ci_lo", "ci_hi", "note"]

    def row(kind, method, n, q, val, rep, note=""):
        lo, hi = ci(rep) if rep is not None else (np.nan, np.nan)
        rows.append(dict(kind=kind, method=method, N=n, quantity=q, value=float(val), ci_lo=lo, ci_hi=hi, note=note))
    for c, z in Z.items():
        m, n = c.split(":"); k = int(z["K"])
        s2, b2 = boot.mean(z["V"] / z["S"]), boot.mean((z["M"] - z["V"] / k) / z["S"])
        q = {"sigma": tuple(map(root, s2)), "b2": b2, "b": tuple(map(root, b2)), "rel_l2_single": boot.mean(z["rel_draws"][:, 0]),
             "rel_l2_all_draws": boot.mean(z["rel_draws"]), "rel_l2_kmean": boot.mean(z["rel_kmean"]), "crps": boot.mean(z["crps"])}
        Q[c] = q
        neg = int((b2[1] < 0).sum())
        for name, (v, rep) in q.items():
            row("level", m, n, name, v, rep, f"b2 < 0 in {neg} bootstrap resamples" if name == "b" and neg else "")
        row("level", m, n, "div_rel_single_median", np.median(z["div_single"]), None, "median over frames")
        row("level", m, n, "n_nonfinite_draws", int(z["n_nonfinite"]), None)
    row("level", "target", "", "div_rel_median", np.median(z0["div_target"]), None, "median over frames")

    def compare(ca, cb, label, n):
        for name in ("sigma", "b"):
            (va, ra), (vb, rb) = Q[ca][name], Q[cb][name]
            row("ratio", label, n, name, va / vb, ra / rb, "main indicator r(N)" if name == "sigma" and label == "A1/A0u" else "")
        for name in Q[ca]:
            (va, ra), (vb, rb) = Q[ca][name], Q[cb][name]
            row("difference", label.replace("/", "-"), n, name, va - vb, ra - rb)
    ns = [n for n in (5, 10, 20, 50, 100) if f"A0u:{n}" in Z and f"A1:{n}" in Z]
    ratio = {}
    for n in ns:
        compare(f"A1:{n}", f"A0u:{n}", "A1/A0u", n)
        (va, ra), (vb, rb) = Q[f"A1:{n}"]["sigma"], Q[f"A0u:{n}"]["sigma"]
        ratio[n] = (va / vb, ra / rb)
    for n0, n1 in zip(ns, ns[1:]):
        row("r change", "A1/A0u", f"{n0}->{n1}", "r(N1) - r(N0)", ratio[n1][0] - ratio[n0][0], ratio[n1][1] - ratio[n0][1])
    if len(ns) > 2:
        row("r change", "A1/A0u", f"{ns[0]}->{ns[-1]}", "r(N1) - r(N0)", ratio[ns[-1]][0] - ratio[ns[0]][0],
            ratio[ns[-1]][1] - ratio[ns[0]][1])
    for n in (50, 100):
        if f"A0:{n}" in Z and f"A0u:{n}" in Z:
            compare(f"A0:{n}", f"A0u:{n}", "A0/A0u", n)
    write_csv(os.path.join(a.out_dir, "e1_steps.csv"), rows, cols)
    if len(ns) < 2:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def xaxis(ax):
        style(ax); ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels(ns); ax.minorticks_off()
        ax.set_xlabel("number of steps N", color=MUTED, fontsize=9)
    err = lambda qs: np.array([[max(v - ci(r)[0], 0), max(ci(r)[1] - v, 0)] for v, r in qs]).T
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    v = [ratio[n][0] for n in ns]
    ax.errorbar(ns, v, yerr=err([ratio[n] for n in ns]), color=BLUE, lw=2, marker="o", ms=7, elinewidth=1.4, capsize=3)
    for n, q in zip(ns, v):
        ax.annotate(f"{q:.2f}", (n, q), textcoords="offset points", xytext=(7, -12), fontsize=8, color=INK)
    ax.axhline(1, color=MUTED, lw=1, ls="--"); xaxis(ax)
    ax.set_ylabel("r(N) = spread A1 / spread A0u", color=INK, fontsize=9)
    ax.set_title("Spread between draws: initial noise vs implied noise", color=INK, fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "fig1_spread-ratio_vs_steps.png"), dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, name, tt in ((axes[0], "sigma", "Spread between draws, sigma"), (axes[1], "b", "Error of the mean, b")):
        for m, col, lab in (("A0u", BLUE, "A0u  implied noise (no constraint)"), ("A1", ORANGE, "A1  initial noise (no constraint)")):
            qs = [Q[f"{m}:{n}"][name] for n in ns]
            ax.errorbar(ns, [q[0] for q in qs], yerr=err(qs), color=col, lw=2, marker="o", ms=6, elinewidth=1.2, capsize=3, label=lab)
        xaxis(ax); ax.set_ylim(bottom=0); ax.set_title(tt, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("relative to the target rms", color=INK, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(os.path.join(a.out_dir, "fig2_sigma-b_vs_steps.png"), dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- E2
def proj_stats(con, ctx, x_pre, x_post, y1):
    """Per-sample quantities of one projection (module docstring), normalized space, u and v, fp64 sums. dict of (B,)."""
    from fm.constrained import jacobian
    B, ch = x_pre.shape[0], x_pre.shape[1] // C
    uv = lambda q: q.reshape(B, ch, C, *q.shape[-2:])[:, :, :2].flatten(1).double()
    d, e = uv(x_post) - uv(x_pre), uv(y1) - uv(x_pre)
    with torch.enable_grad():
        J = jacobian(con, x_pre, ctx).detach()
    m = J.shape[1]
    J = J.reshape(B, m, ch, C, *x_pre.shape[-2:])[:, :, :, :2].flatten(2).double()
    A = J @ J.transpose(1, 2)

    def in_range(q):  # (|P_J q|^2, |q - P_J q|)
        w = (J @ q.unsqueeze(-1)).squeeze(-1)
        lam = torch.linalg.solve(A, w)
        return (w * lam).sum(1).clamp(min=0), (q - (J.transpose(1, 2) @ lam.unsqueeze(-1)).squeeze(-1)).norm(dim=1)
    dn, en, de = d.norm(dim=1), e.norm(dim=1), (d * e).sum(1)
    nz = dn > 0
    nan = torch.full_like(dn, float("nan"))
    cos = torch.where(nz, de / (dn * en).clamp(min=1e-300), nan)
    return dict(ratio=dn / en, cos=cos, margin=torch.where(nz, cos - dn / (2 * en), nan), rho=in_range(e)[0].sqrt() / en,
                h_pre=con.h(x_pre, ctx).norm(dim=1).double(), h_post=con.h(x_post, ctx).norm(dim=1).double(),
                range_res=torch.where(nz, in_range(d)[1] / dn.clamp(min=1e-300), nan), e_norm=en, d_norm=dn, de=de,
                e_after=(e - d).norm(dim=1))


def dir_file(out, run, mode):
    return os.path.join(out, "raw", f"direction_{os.path.basename(run.rstrip('/'))}_{mode}.npz")


@torch.no_grad()
def run_direction(a, todo, device):
    from fm.constrained import constrained_sample
    data = ValSubset(a, device)
    for run in dict.fromkeys(r for r, _ in todo):
        model, step = load_xpred(run, a.ckpt, device)
        for mode in [m for r, m in todo if r == run]:
            g = torch.Generator(device=device).manual_seed(a.seed)
            rec, t0 = {}, time.time()
            for b in data.batches:
                draws = []
                for _ in range(a.K):
                    cur = {"prev": None, "stats": [], "t": []}

                    def probe(i, t, y, x_pre, x_post):
                        final = i == a.steps
                        if mode == "A3p" and not final:
                            return
                        s = proj_stats(data.con, b["ctx"], x_pre, x_post, b["y1"])
                        s["change"] = torch.full_like(s["cos"], float("nan"))
                        if not final:
                            f = lambda q: q.reshape(q.shape[0], T_OUT, C, H, W)[:, :, :2].flatten(1).double()
                            if cur["prev"] is not None:
                                s["change"] = (f(x_pre) - f(cur["prev"])).norm(dim=1) / f(x_pre).norm(dim=1)
                            cur["prev"] = x_pre
                        else:
                            cur["pre"], cur["post"] = data.phys(b, x_pre), data.phys(b, x_post)
                        cur["stats"].append(s)
                    _, info = constrained_sample(model, b["cond"], b["shape"], a.steps, data.con, b["ctx"],
                                                 {"A2p": "pcfm", "A3p": "final_only"}[mode], generator=g, newton_tol=a.newton_tol,
                                                 newton_max_iter=a.newton_max_iter, eps=a.eps, retreat="implied",
                                                 return_info=True, probe=probe)
                    o = {k: torch.stack([s[k] for s in cur["stats"]], 1) for k in cur["stats"][0]}  # (B, stages)
                    o.update(rel_pre=rel_l2(cur["pre"], b["yp"]), rel_post=rel_l2(cur["post"], b["yp"]),
                             newton_iters=info["newton_iters"], final_h=info["newton_res"][-1])
                    draws.append((o, cur["pre"], cur["post"]))
                out = {k: torch.stack([d[0][k] for d in draws], 1) for k in draws[0][0]}  # (B, K[, stages])
                for j, name in ((1, "kmean_rel_pre"), (2, "kmean_rel_post")):
                    out[name] = rel_l2(torch.stack([d[j] for d in draws]).mean(0), b["yp"])
                for k, v in out.items():
                    rec.setdefault(k, []).append(v.cpu())
            rec = {k: torch.cat(v) for k, v in rec.items()}
            stage = np.array(list(range(a.steps)) + [-1] if mode == "A2p" else [-1])  # -1 = final projection
            save_npz(dir_file(a.out_dir, run, mode), **rec, stage=stage, t=np.where(stage < 0, 1.0, stage / a.steps),
                     sim_id=np.array(data.sim_ids), val_index=data.idx, K=a.K, N=a.steps, seed=a.seed, ckpt_step=step, run=run,
                     newton_tol=a.newton_tol, seconds=time.time() - t0)
            print(f"{os.path.basename(run)} {mode} rel pre {float(rec['rel_pre'].mean()):.5f} post {float(rec['rel_post'].mean()):.5f} "
                  f"not converged {int((~(rec['final_h'] < a.newton_tol)).sum())} ({time.time() - t0:.0f}s)", flush=True)
        del model; torch.cuda.empty_cache()


def summarize_direction(a):
    names = {"ratio": "|delta|/|e|", "cos": "cos(delta,e)", "margin": "cos - |delta|/(2|e|)", "rho": "rho = |P_J e|/|e|",
             "change": "|x_t - x_(t-1/N)|/|x_t|", "h_pre": "|h| before", "h_post": "|h| after",
             "range_res": "|delta - P_J delta|/|delta|"}
    cols = ["model", "mode", "stage", "t", "quantity", "median", "q25", "q75", "mean", "ci_lo", "ci_hi", "n", "n_excluded", "note"]
    rows, Z = [], {}
    for run in a.run:
        for mode in a.modes:
            z = np.load(dir_file(a.out_dir, run, mode)); mdl = os.path.basename(run.rstrip("/")).split("_")[0]
            Z[mdl, mode] = z
            boot = Boot(z["sim_id"], a.boot)

            def row(stage, t, name, v, note="", excluded=0):
                ok = v[np.isfinite(v)]; p, rep = boot.mean(v); lo, hi = ci(rep)
                q = np.quantile(ok, [.5, .25, .75]) if ok.size else [np.nan] * 3
                rows.append(dict(model=mdl, mode=mode, stage=stage, t=t, quantity=name, median=float(q[0]), q25=float(q[1]),
                                 q75=float(q[2]), mean=float(p), ci_lo=lo, ci_hi=hi, n=int(ok.size), n_excluded=excluded, note=note))
            for j, (s, t) in enumerate(zip(z["stage"], z["t"])):
                st = "final" if s < 0 else int(s)
                zero = int((z["d_norm"][:, :, j] == 0).sum())
                for k, lab in names.items():
                    v = z[k][:, :, j]
                    if not np.isfinite(v).any():
                        continue
                    row(st, float(t), lab, v, "approximation: J before the projection, which may iterate" if s < 0 and k in ("rho", "range_res") else "",
                        zero if k in ("cos", "margin", "range_res") else 0)
                m = z["margin"][:, :, j]
                row(st, float(t), "fraction with lower error (margin > 0)", np.where(np.isfinite(m), m > 0, np.nan).astype(float),
                    "delta = 0 left out", zero)
            for pre, post, lab in (("rel_pre", "rel_post", "Rel L2 (physical) single draws"),
                                   ("kmean_rel_pre", "kmean_rel_post", "Rel L2 (physical) K mean")):
                row("final", 1.0, lab + " before", z[pre]); row("final", 1.0, lab + " after", z[post])
                row("final", 1.0, lab + " after - before", z[post] - z[pre], "paired")
                row("final", 1.0, lab + " fraction improved", (z[post] < z[pre]).astype(float))
            nc = ~(z["final_h"] < float(z["newton_tol"]))
            row("final", 1.0, "newton iterations", z["newton_iters"].astype(float), f"{int(nc.sum())} draws not converged")
    write_csv(os.path.join(a.out_dir, "e2_direction.csv"), rows, cols)
    mdls = [os.path.basename(r.rstrip("/")).split("_")[0] for r in a.run]
    if "A2p" not in a.modes:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def figure(series, fname, title, log):
        fig, axes = plt.subplots(1, len(mdls), figsize=(5.2 * len(mdls), 4.0), sharey=True, squeeze=False)
        for ax, mdl in zip(axes[0], mdls):
            z = Z[mdl, "A2p"]; n = len(z["stage"]) - 1; t = z["t"][:n]
            for j, (f, col, lab) in enumerate(series):
                v = f(z); st = v[:, :, :n].reshape(-1, n)
                q = np.nanquantile(st, [.25, .5, .75], axis=0)
                ax.fill_between(t, q[0], q[2], color=col, alpha=.15, lw=0); ax.plot(t, q[1], color=col, lw=2, label=lab)
                if (mdl, "A3p") in Z:
                    w = f(Z[mdl, "A3p"])[:, :, 0]; w = w[np.isfinite(w)]; qq = np.quantile(w, [.25, .5, .75])
                    ax.errorbar([1.0 + .03 * j], [qq[1]], yerr=[[qq[1] - qq[0]], [qq[2] - qq[1]]], color=col, marker="s", ms=7, mec="white",
                                elinewidth=1.4, capsize=3, ls="none")
            style(ax); ax.set_title(mdl, color=INK, fontsize=10, loc="left"); ax.set_xlabel("t (0 = noise, 1 = data)", color=MUTED, fontsize=9)
            if log:
                ax.set_yscale("log")
            else:
                ax.axhline(0, color=MUTED, lw=1, ls="--")
        h, l = axes[0][0].get_legend_handles_labels()
        h.append(plt.Line2D([], [], color=MUTED, marker="s", ls="none")); l.append("squares at t = 1: final projection of A3'")
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK)
        fig.suptitle(title, x=.01, ha="left", color=INK, fontsize=10.5)
        fig.tight_layout(rect=(0, .07, 1, .98)); fig.savefig(os.path.join(a.out_dir, fname), dpi=150); plt.close(fig)
    sub = "A2' per-step projection, median and interquartile range"
    figure(((lambda z: z["cos"], BLUE, "cos(delta, e)"), (lambda z: z["ratio"] / 2, ORANGE, "threshold |delta| / (2|e|)")),
           "fig3_cos-vs-threshold.png", "Direction of the correction: " + sub, False)
    figure(((lambda z: z["ratio"], BLUE, "|delta| / |e|"), (lambda z: z["rho"], ORANGE, "rho = |P_J e| / |e|")),
           "fig4_size-and-ceiling.png", "Size of the correction and largest removable part of the error: " + sub, True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["steps", "direction"])
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--omega", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--configs", nargs="+", default=E1_CONFIGS, help="steps: LABEL:N, LABEL in A0u A1 A0")
    ap.add_argument("--modes", nargs="+", default=["A2p", "A3p"], choices=["A2p", "A3p"])
    ap.add_argument("--steps", type=int, default=20, help="direction: Euler grid")
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=9)
    ap.add_argument("--n-max", type=int, default=None, help="checks only: first n samples of the subset")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--newton-tol", type=float, default=1e-5)
    ap.add_argument("--newton-max-iter", type=int, default=20)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--data-root", default="/work/b314513067/pi-lfm/data_v2.0.1")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.cmd == "steps":
        if len(a.run) != 1 or any(c.split(":")[0] not in ("A0u", "A1", "A0") for c in a.configs):
            sys.exit("steps needs one --run and --configs LABEL:N with LABEL in A0u, A1, A0")
        todo = [c for c in a.configs if not os.path.exists(steps_file(a.out_dir, c))]
    else:
        todo = [(r, m) for r in a.run for m in a.modes if not os.path.exists(dir_file(a.out_dir, r, m))]
    if todo:
        if not torch.cuda.is_available():
            sys.exit("CUDA not available")
        (run_steps if a.cmd == "steps" else run_direction)(a, todo, "cuda:0")
    if not a.no_summary:
        summarize_steps(a, a.configs) if a.cmd == "steps" else summarize_direction(a)
    json.dump(vars(a), open(os.path.join(a.out_dir, f"{a.cmd}_args.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
