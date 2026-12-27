"""pcfm_followup (docs/pcfm_xpred/TASK_2026-12-27_pcfm-followup.md): follow-up checks on the real VAL subset (never test).
Data classes, bootstrap and plotting style come from scripts/pcfm_mechanism_val.py; S9 = S9_mechanism-val of pcfm_mechanism.
GPU jobs except target; existing raw files are not recomputed (then only the CSV and the figure are rebuilt, no GPU needed);
--no-summary writes the raw files only.

  python scripts/pcfm_followup_val.py target --model R6 --steps-npz E1/raw/steps_A0u_N20.npz \
      --direction-npz E2/raw/direction_R6_xpred_w512_A3p.npz --out-dir DIR
  python scripts/pcfm_followup_val.py modes --run R6 --omega OMEGA.npz --out-dir DIR
  python scripts/pcfm_followup_val.py timing --run R6 R6num --omega OMEGA.npz --s9 S9 --out-dir DIR
  python scripts/pcfm_followup_val.py few-steps --run R6 --omega OMEGA.npz --s9 S9 --out-dir DIR
  python scripts/pcfm_followup_val.py div-target --run R6 R6num --omega OMEGA.npz --geometry GEOM_real.npz --out-dir DIR

target (H1), CPU only, from existing per-sample files. Per sample, with d = the 20 per-frame div_rel values, tau = div_rel of
the last input frame, y = target, x = draw 0 of A0u at N = 20:
  T = |tau - d(y)|_2 (error of the target value),  M = |d(x) - d(y)|_2 (error of the model),  signed errors = frame means of
  d(x) - d(y) and tau - d(y),  change = Rel L2 after - before the final projection of A3', draw 0.
T and M live in the space of div_rel, not along the projection direction in the velocity field (approximation).
Both files must hold the same samples: val_index, seed, K, checkpoint step and run, and rel_draws[:, 0] == rel_pre[:, 0].

modes (H2). Inputs: the trajectories of the subset sorted by Re, --n-inputs equally spaced ones, the middle subset sample of
each. Per input --modes-k draws (P39: normalized space, u and v) of A0u and A1 for N = 5 ... 100, all from the same initial noise.
From the A0u draws at N = 100 (the first K = 32, 64, 128 of them), split at random into halves A and B: principal directions of
A, s_k^2 = unbiased variance of B along direction k, phi = sum s_k^2 / total variance of B.
  r_pred(N) = sqrt(sum_k g_A1(s_k, N)^2 / sum_k g_A0u(s_k, N)^2)
with g the final spread of the scalar Gaussian model with the exact denoiser (scalar_spread). Range for the uncovered variance U:
it gets the shrinkage of the covered part, U_N = U sum g_A0u^2 / sum s_k^2, and an amplification of 1 (low) or the largest one of
the covered modes (high). Measured r(N) = sqrt(total variance A1 / A0u) over all draws. Auxiliary: the measured ratio of the B
draws inside the covered directions; the spread of r_pred over --n-splits random splits (split 0 is the main one). Pooled over
inputs = sums over all inputs before the ratio; CI: bootstrap over the inputs.

timing (H3). A2' with project_from = --project-from, compared with A2' (0) and A3' (1) of S9 on the same draws and with A0u.
Fields: A0u at N = 20, per-frame div_rel of the network output at t = 0 (draw 0), the mean of the K draws, draw 0 and the target.
The A0u Rel L2 must equal rel_pre of S9's A3' (same noise).

few-steps (H4). A0u at N = 1, 2, 3 (raw files by pcfm_mechanism_val steps) next to S9's N = 5 ... 100. Spread / error ratio =
sqrt((K + 1) / K) sigma / sqrt(mean(M / S)).

div-target (H5). P = Leray projection (fm/leray.py from leray-xpred 812d7fb; physical units, free, Omega; v scale raw or vr = v/r),
Q = I - P. Reference fields f: f0 = 0, f-last = last input frame, f-mean = mean of the input frames, f-fit = a_k f_last + b_k f_mean
per output frame k, least squares of |Q(y - f)|^2 summed over real TRAIN samples (stride --train-stride). x' = x - Q(x - f).
C_f = |Q(y - f)| / |y|, E = |Q(x - y)| / |y|; |x' - y|^2 = |P(x - y)|^2 + |Q(y - f)|^2 is checked per sample. x = A0 (euler_sample),
N = 20, draw 0 and K mean. Control: x + beta (f_last - x). Correlation over Omega of D y_k and D f_last per output frame k.
Everything also for the trajectories that are not in real train (P41).

Confidence intervals: 95 % percentile bootstrap over whole trajectories (sim_id), --boot resamples.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.pcfm_mechanism_val import (BLUE, C, GREEN, H, INK, MUTED, ORANGE, T_OUT, W, YELLOW, Boot, ValSubset, ci,  # noqa: E402
                                        frames_div_rel, load_xpred, rel_l2, save_npz, style, write_csv)

NK = dict(newton_tol=1e-5, newton_max_iter=20, eps=1e-6)
MODE_N = (5, 10, 20, 50, 100)
MODE_K = (32, 64, 128)
REFS = ("f0", "f-last", "f-mean", "f-fit")
BETAS = (0.1, 0.2, 0.3, 0.4, 0.5)


def label(run):
    return os.path.basename(run.rstrip("/")).split("_")[0]


class Rows(list):
    """CSV rows: a point value with a bootstrap CI and, for per-sample data, the quartiles."""

    def __init__(self, *keys):
        super().__init__()
        self.keys = list(keys)

    def add(self, val, rep=None, x=None, note="", **key):
        lo, hi = ci(rep) if rep is not None else (np.nan, np.nan)
        x = None if x is None else np.asarray(x, np.float64)[np.isfinite(x)]
        m = np.quantile(x, [.5, .25, .75]) if x is not None and len(x) else [np.nan] * 3
        self.append(dict(key, value=float(val), ci_lo=lo, ci_hi=hi, median=float(m[0]), q25=float(m[1]), q75=float(m[2]),
                         n="" if x is None else int(x.size), note=note))

    def write(self, path):
        write_csv(path, self, self.keys + ["value", "ci_lo", "ci_hi", "median", "q25", "q75", "n", "note"])


def new_fig(*a, **k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt.subplots(*a, **k)


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("figure", path)


def err(v, reps):
    """asymmetric error bars (2, n) from bootstrap replicates."""
    c = [ci(r) for r in reps]
    return np.array([[max(a - lo, 0) for a, (lo, _) in zip(v, c)], [max(hi - a, 0) for a, (_, hi) in zip(v, c)]])


def spearman(x, y):
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def boot_stat(boot, f, *v):
    """f on the samples of every trajectory resample (samples of a trajectory stay together) -> (point, replicates)."""
    members = [np.flatnonzero(boot.inv == u) for u in range(len(boot.u))]
    reps = []
    for w in boot.w:
        q = np.concatenate([members[u] for u in np.repeat(np.arange(len(members)), w.astype(int))])
        reps.append(f(*[a[q] for a in v]))
    return f(*v), np.array(reps)


# ---------------------------------------------------------------------------------------------------------- H1
def target(a):
    s, p = np.load(a.steps_npz), np.load(a.direction_npz)
    for k in ("val_index", "sim_id", "seed", "K", "ckpt_step", "run"):
        assert np.array_equal(s[k], p[k]), f"{k} differs between the two files"
    gap = float(np.abs(s["rel_draws"][:, 0] - p["rel_pre"][:, 0]).max())
    print(f"same draw 0 in both files: max |rel_draws - rel_pre| = {gap:.3e}")
    if gap > a.same_tol:
        sys.exit("the two files do not hold the same draws")
    dy, dx, tau = s["div_target"].astype(np.float64), s["div_single"].astype(np.float64), s["tau"].astype(np.float64)[:, None]
    T, M = np.linalg.norm(tau - dy, axis=1), np.linalg.norm(dx - dy, axis=1)
    sx, st = (dx - dy).mean(1), (tau - dy).mean(1)
    ch = p["rel_post"][:, 0] - p["rel_pre"][:, 0]
    boot, n = Boot(s["sim_id"], a.boot), len(T)
    rows, cols = [], ["quantity", "group", "value", "ci_lo", "ci_hi", "median", "q25", "q75", "n", "note"]

    def row(q, v, rep=None, group="all", x=None, cnt=n, note=""):
        lo, hi = ci(rep) if rep is not None else (np.nan, np.nan)
        m = np.quantile(x, [.5, .25, .75]) if x is not None and len(x) else [np.nan] * 3
        rows.append(dict(quantity=q, group=group, value=float(v), ci_lo=lo, ci_hi=hi, median=float(m[0]), q25=float(m[1]),
                         q75=float(m[2]), n=int(cnt), note=note))
    for name, v in (("T = |tau - d(y)|", T), ("M = |d(x) - d(y)|", M), ("M - T", M - T), ("signed error of the model, d(x) - d(y)", sx),
                    ("signed error of the target value, tau - d(y)", st), ("|d(x) - tau|", np.linalg.norm(dx - tau, axis=1)),
                    ("Rel L2 change of A3' (after - before)", ch)):
        row(name, *boot.mean(v), x=v, note="value = mean")
    row("median T / median M", *boot_stat(boot, lambda t, m: np.median(t) / np.median(m), T, M))
    row("signed errors have the same sign", *boot.mean((sx * st > 0).astype(float)), note="fraction of samples")
    better, imp = T < M, ch < 0
    row("fraction T < M", *boot.mean(better.astype(float)))
    row("fraction improved", *boot.mean(imp.astype(float)))
    for g, sel in (("T < M", better), ("T >= M", ~better)):
        w = lambda v: np.where(sel, v, np.nan).astype(float)
        row("fraction improved", *boot.mean(w(imp)), group=g, cnt=sel.sum())
        row("Rel L2 change", *boot.mean(w(ch)), group=g, x=ch[sel], cnt=sel.sum())
        for lab, k in (("improved", sel & imp), ("not improved", sel & ~imp)):
            row("2 x 2 table: Rel L2 change", *boot.mean(np.where(k, ch, np.nan)), group=f"{g}, {lab}", x=ch[k], cnt=k.sum())
    row("difference of the fraction improved, (T < M) - (T >= M)",
        *boot_stat(boot, lambda b, i: i[b].mean() - i[~b].mean(), better, imp))
    row("Spearman(M - T, Rel L2 change)", *boot_stat(boot, spearman, M - T, ch),
        note="negative: larger gain where the target value is the better one")
    os.makedirs(a.out_dir, exist_ok=True)
    f = lambda x: os.path.join(a.out_dir, x)
    write_csv(f(f"h1_target_{a.model}.csv"), rows, cols)
    write_csv(f(f"h1_target_{a.model}_per-sample.csv"),
              [dict(val_index=int(s["val_index"][i]), sim_id=str(s["sim_id"][i]), T=T[i], M=M[i], signed_model=sx[i], signed_target=st[i],
                    rel_l2_before=p["rel_pre"][i, 0], rel_l2_after=p["rel_post"][i, 0], change=ch[i]) for i in range(n)],
              ["val_index", "sim_id", "T", "M", "signed_model", "signed_target", "rel_l2_before", "rel_l2_after", "change"])
    for r in rows:
        print({k: (float(f"{v:.5g}") if isinstance(v, float) else v) for k, v in r.items() if v != ""})
    fig, ax = new_fig(figsize=(5.6, 5.2))
    for sel, col, mk, lab in ((~imp, ORANGE, "^", "Rel L2 not improved"), (imp, BLUE, "o", "Rel L2 improved")):
        ax.scatter(M[sel], T[sel], s=16, color=col, marker=mk, alpha=.6, lw=0, label=f"{lab} ({int(sel.sum())})")
    lim = [min(T.min(), M.min()) * .9, max(T.max(), M.max()) * 1.1]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--", label="T = M")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    style(ax)
    ax.set_xlabel("M: error of the model's div_rel", color=INK, fontsize=9)
    ax.set_ylabel("T: error of the target value", color=INK, fontsize=9)
    ax.set_title(f"{a.model}: is the target value closer to the truth than the model?\nbelow the line: yes", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    save_fig(fig, f(f"fig_h1_target-vs-model_{a.model}.png"))


# ---------------------------------------------------------------------------------------------------------- H2
def scalar_spread(s, N):
    """Final spread of the scalar Gaussian model (data N(0, s^2), exact denoiser K(t) y, initial noise of unit variance):
    (g_A1, g_A0u) for an array of s."""
    s2 = np.asarray(s, np.float64) ** 2
    c, y = np.ones_like(s2), np.ones_like(s2)
    for k in range(N):
        t = k / N
        K = t * s2 / (t * t * s2 + (1 - t) ** 2)
        c = c + (K * c - c) / (N * (1 - t))
        y = (k + 1) / N * K * y + (1 - (k + 1) / N)
    return np.abs(y), np.abs(c)


def split_modes(X, ia, ib):
    """X (K, D): orthonormal principal directions of the draws ia -> (V (D, m), s2 (m,) = variance of the draws ib along V, total variance of
    the draws ib); fp64. Directions of A without variance (fewer modes than draws) are zero columns: normalizing their round-off
    would count the variance of other directions twice."""
    import torch
    A, B = X[ia].double(), X[ib].double()
    A, B = A - A.mean(0), B - B.mean(0)
    w, U = torch.linalg.eigh(A @ A.T)
    w, U = w[1:].flip(0), U[:, 1:].flip(1)  # one direction is lost to the mean
    V = A.T @ U * torch.where(w > 1e-10 * w[0], w.clamp(min=1e-300).rsqrt(), torch.zeros_like(w))
    dof = len(ib) - 1
    return V, (B @ V).pow(2).sum(0) / dof, B.pow(2).sum() / dof


def pred_sums(s2, tot, N):
    """One input: (A1, A0u) summed variances of the covered modes, then with the uncovered part: A1 low, A1 high, A0u."""
    g1, g0 = scalar_spread(np.sqrt(s2), N)
    a1, a0 = (g1 ** 2).sum(), (g0 ** 2).sum()
    U = max(tot - s2.sum(), 0.0) * a0 / s2.sum()
    ok = g0 > 0
    return np.array([a1, a0, a1 + U, a1 + ((g1[ok] / g0[ok]) ** 2).max() * U, a0 + U])


def half_splits(K, n, seed=0):
    g = np.random.default_rng(seed)
    p = [g.permutation(K) for _ in range(n)]
    return [(q[:K // 2], q[K // 2:]) for q in p]


def uv_flat(y):
    return y.reshape(y.shape[0], T_OUT, C, *y.shape[-2:])[:, :, :2].flatten(1)


def mode_record(X, n_splits):
    """X[(method, N)] = (K, D) draws of one input (torch). Per-input arrays of the raw file."""
    K = len(X["A0u", 100])
    r = {f"var_{m}": np.array([float(X[m, N].double().var(0, unbiased=True).sum()) for N in MODE_N]) for m in ("A0u", "A1")}
    for k in [q for q in MODE_K if q <= K]:
        s2s, tots = [], []
        for j, (ia, ib) in enumerate(half_splits(k, n_splits)):
            V, s2, tot = split_modes(X["A0u", 100], ia, ib)
            s2s.append(s2.cpu().numpy()); tots.append(float(tot))
            if j == 0:  # the same B draws of every configuration inside the covered directions
                for m in ("A0u", "A1"):
                    r[f"covered_{m}_K{k}"] = np.array([float((X[m, N][ib].double() @ V).var(0, unbiased=True).sum()) for N in MODE_N])
        r[f"s2_K{k}"], r[f"tot_K{k}"] = np.stack(s2s), np.array(tots)
    return r


def modes_run(a, device):
    import torch
    from fm.constrained import constrained_sample
    data = ValSubset(a, device)
    model, step = load_xpred(a.run[0], a.ckpt, device)
    sims = sorted(set(data.sim_ids), key=lambda s: int(str(s).split(".")[0]))
    pick = [sims[i] for i in np.unique(np.linspace(0, len(sims) - 1, a.n_inputs).round().astype(int))]
    pos = []
    for s in pick:
        q = np.flatnonzero(np.array(data.sim_ids) == s)
        pos.append(int(q[len(q) // 2]))
    rec, t0 = [], time.time()
    for j, p in enumerate(pos):
        b = data.batches[p // a.batch_size]
        cond = b["cond"][p % a.batch_size][None].expand(a.modes_k, -1, -1, -1).contiguous()
        X = {}
        for N in MODE_N:
            for m, ret in (("A0u", "implied"), ("A1", "init")):
                g = torch.Generator(device=device).manual_seed(1000 * (a.seed + 1) + j)
                y = constrained_sample(model, cond, (a.modes_k, T_OUT * C, H, W), N, None, None, "interp", generator=g, retreat=ret,
                                       allow_below_floor=(m == "A0u"))
                X[m, N] = uv_flat(y)
        assert all(bool(torch.isfinite(v).all()) for v in X.values())
        rec.append(mode_record(X, a.n_splits))
        print(f"input {j} sim {pick[j]} r {np.round(np.sqrt(rec[-1]['var_A1'] / rec[-1]['var_A0u']), 3)} ({time.time() - t0:.0f}s)", flush=True)
    save_npz(os.path.join(a.out_dir, "raw", f"modes_{label(a.run[0])}.npz"), **{k: np.stack([r[k] for r in rec]) for k in rec[0]},
             sim_id=np.array(pick), val_index=data.idx[pos], K=a.modes_k, N=np.array(MODE_N), seed=a.seed, ckpt_step=step, run=a.run[0],
             seconds=time.time() - t0)


def modes_summary(a):
    z = np.load(os.path.join(a.out_dir, "raw", f"modes_{label(a.run[0])}.npz"))
    n = len(z["sim_id"]); Ks = [k for k in MODE_K if f"s2_K{k}" in z.files]
    w = np.random.default_rng(0).integers(0, n, (a.boot, n))
    rows = Rows("input", "K", "N", "quantity")
    ratio = lambda x1, x0: (np.sqrt(x1.sum(0) / x0.sum(0)), np.sqrt(x1[w].sum(1) / x0[w].sum(1)))
    meas, mrep = ratio(z["var_A1"], z["var_A0u"])
    for i, N in enumerate(MODE_N):
        rows.add(meas[i], mrep[:, i], input="pooled", K=int(z["K"]), N=N, quantity="measured r")
        for j in range(n):
            rows.add(np.sqrt(z["var_A1"][j, i] / z["var_A0u"][j, i]), input=z["sim_id"][j], K=int(z["K"]), N=N, quantity="measured r")
    P = {}
    cases = {"r_pred": (0, 1), "r_pred, uncovered part amplified by 1": (2, 4), "r_pred, uncovered part amplified by the covered maximum": (3, 4)}
    for k in Ks:
        s2, tot = z[f"s2_K{k}"], z[f"tot_K{k}"]
        phi, top = s2[:, 0].sum(1) / tot[:, 0], np.sqrt(s2[:, 0].max(1))
        rows.add(phi.mean(), phi[w].mean(1), x=phi, input="pooled", K=k, N="", quantity="phi, covered share of the variance", note="value = mean over inputs")
        rows.add(top.mean(), top[w].mean(1), x=top, input="pooled", K=k, N="", quantity="largest s_k", note="value = mean over inputs")
        for j in range(n):
            rows.add(phi[j], input=z["sim_id"][j], K=k, N="", quantity="phi, covered share of the variance")
        for i, N in enumerate(MODE_N):
            v = np.array([[pred_sums(s2[j, q], tot[j, q], N) for j in range(n)] for q in range(s2.shape[1])])  # (split, input, 5)
            for name, (x1, x0) in cases.items():
                p, rep = ratio(v[0, :, x1], v[0, :, x0]); P[k, N, name] = (float(p), rep)
                rows.add(p, rep, input="pooled", K=k, N=N, quantity=name)
            rows.add(P[k, N, "r_pred"][0] / meas[i], P[k, N, "r_pred"][1] / mrep[:, i], input="pooled", K=k, N=N, quantity="r_pred / measured r")
            c, crep = ratio(z[f"covered_A1_K{k}"][:, i], z[f"covered_A0u_K{k}"][:, i])
            rows.add(c, crep, input="pooled", K=k, N=N, quantity="measured r inside the covered directions (auxiliary)")
            sp = np.sqrt(v[:, :, 0].sum(1) / v[:, :, 1].sum(1))
            rows.add(sp.mean(), x=sp, input="pooled", K=k, N=N, quantity="r_pred over random splits (auxiliary)", note=f"sd {sp.std():.4f}")
            for j in range(n):
                rows.add(np.sqrt(v[0, j, 0] / v[0, j, 1]), input=z["sim_id"][j], K=k, N=N, quantity="r_pred")
    rows.write(os.path.join(a.out_dir, "h2_modes.csv"))
    fig, ax = new_fig(figsize=(6.4, 4.4)); k = Ks[-1]
    q = lambda name: [P[k, N, name][0] for N in MODE_N]
    lo, hi = list(cases)[1:]
    ax.fill_between(MODE_N, q(lo), q(hi), color=ORANGE, alpha=.18, lw=0, label="range for the variance not covered")
    ax.errorbar(MODE_N, q("r_pred"), yerr=err(q("r_pred"), [P[k, N, "r_pred"][1] for N in MODE_N]), color=ORANGE, lw=2, marker="s", ms=6, capsize=3,
                label=f"predicted from the measured modes, K = {k}")
    ax.errorbar(MODE_N, meas, yerr=err(meas, list(mrep.T)), color=BLUE, lw=2, marker="o", ms=6, capsize=3, label=f"measured, {label(a.run[0])}")
    style(ax); ax.set_xscale("log"); ax.set_xticks(MODE_N); ax.set_xticklabels(MODE_N); ax.minorticks_off(); ax.set_ylim(bottom=0)
    ax.set_xlabel("number of steps N", color=MUTED, fontsize=9); ax.set_ylabel("spread, initial noise / implied noise", color=INK, fontsize=9)
    ax.set_title(f"Growth of the spread, {n} inputs", color=INK, fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    save_fig(fig, os.path.join(a.out_dir, "fig_h2_predicted-vs-measured.png"))


# ---------------------------------------------------------------------------------------------------------- H3
def timing_file(a, run, what):
    return os.path.join(a.out_dir, "raw", f"timing_{label(run)}_{what}.npz")


def timing_todo(a):
    return [(r, w) for r in a.run for w in ["fields"] + [f"pf{p:g}" for p in a.project_from] if not os.path.exists(timing_file(a, r, w))]


def timing_run(a, todo, device):
    import torch
    from fm.constrained import constrained_sample
    data = ValSubset(a, device)
    for run in dict.fromkeys(r for r, _ in todo):
        model, step = load_xpred(run, a.ckpt, device)
        for what in [w for r, w in todo if r == run]:
            g, rec, t0 = torch.Generator(device=device).manual_seed(a.seed), {}, time.time()
            for b in data.batches:
                S, o, first = [], {}, []

                def probe(i, t, y, x_pre, x_post):
                    if i == 0:
                        first.append(data.phys(b, x_pre))
                for k in range(a.K):
                    if what == "fields":
                        y = constrained_sample(model, b["cond"], b["shape"], a.steps, None, None, "interp", generator=g, retreat="implied",
                                               probe=probe if k == 0 else None)
                    else:
                        y, info = constrained_sample(model, b["cond"], b["shape"], a.steps, data.con, b["ctx"], "pcfm", generator=g, retreat="implied",
                                                     project_from=float(what[2:]), return_info=True, **NK)
                        o.setdefault("newton_iters", []).append(info["newton_iters"]); o.setdefault("final_h", []).append(info["newton_res"][-1])
                    S.append(data.phys(b, y))
                km = torch.stack(S).mean(0)
                o = {k: torch.stack(v, 1) for k, v in o.items()}
                o.update(rel_draws=torch.stack([rel_l2(s, b["yp"]) for s in S], 1), rel_kmean=rel_l2(km, b["yp"]))
                if what == "fields":
                    o.update({f"div_{n}": frames_div_rel(f, b["ctx"]) for n, f in (("t0", first[0]), ("kmean", km), ("single", S[0]), ("target", b["yp"]))},
                             tau=b["ctx"]["tau"], rel_t0=rel_l2(first[0], b["yp"]))
                for k, v in o.items():
                    rec.setdefault(k, []).append(v.cpu())
            save_npz(timing_file(a, run, what), **{k: torch.cat(v) for k, v in rec.items()}, sim_id=np.array(data.sim_ids), val_index=data.idx,
                     K=a.K, N=a.steps, seed=a.seed, ckpt_step=step, run=run, seconds=time.time() - t0)
            print(label(run), what, f"rel {float(torch.cat(rec['rel_draws']).mean()):.6f} ({time.time() - t0:.0f}s)", flush=True)
        del model; torch.cuda.empty_cache()


def timing_summary(a):
    rows, div, D = Rows("model", "project_from", "quantity"), Rows("model", "quantity", "field"), {}
    for run in a.run:
        m = label(run)
        F = np.load(timing_file(a, run, "fields")); n = len(F["val_index"]); boot = Boot(F["sim_id"], a.boot)
        S9 = {k: np.load(os.path.join(a.s9, "e2_direction", "raw", f"direction_{os.path.basename(run.rstrip('/'))}_{k}.npz")) for k in ("A2p", "A3p")}
        assert all(np.array_equal(z["val_index"][:n], F["val_index"]) and int(z["K"]) == a.K and int(z["seed"]) == a.seed for z in S9.values())
        gap = float(np.abs(F["rel_draws"] - S9["A3p"]["rel_pre"][:n]).max())
        print(f"{m}: A0u here vs S9 (same noise), max |Rel L2 difference| {gap:.2e}")
        if gap > a.same_tol:
            sys.exit("the A0u draws differ from S9")
        X = {0.0: (S9["A2p"]["rel_post"][:n], S9["A2p"]["kmean_rel_post"][:n]), 1.0: (S9["A3p"]["rel_post"][:n], S9["A3p"]["kmean_rel_post"][:n])}
        nc = {0.0: S9["A2p"]["final_h"][:n], 1.0: S9["A3p"]["final_h"][:n]}
        for p in a.project_from:
            z = np.load(timing_file(a, run, f"pf{p:g}"))
            assert np.array_equal(z["val_index"], F["val_index"]) and int(z["seed"]) == a.seed
            X[p] = (z["rel_draws"], z["rel_kmean"]); nc[p] = z["final_h"]
        base = {"A3'": X[1.0], "A0u": (F["rel_draws"], F["rel_kmean"])}
        for p in sorted(X):
            for t, name in ((0, "single draws"), (1, "K mean")):
                k = dict(model=m, project_from=p)
                v = X[p][t]; q, rep = boot.mean(v); rows.add(q, rep, x=v, **k, quantity=f"Rel L2, {name}")
                for bn, bv in base.items():
                    if bn == "A3'" and p == 1:
                        continue
                    d = v - bv[t]; q, rep = boot.mean(d); D[m, p, name, bn] = (float(q), rep)
                    rows.add(q, rep, x=d, **k, quantity=f"Rel L2 minus {bn}, {name}")
                    q, rep = boot.mean((d < 0).astype(float)); rows.add(q, rep, **k, quantity=f"fraction better than {bn}, {name}")
                    if t == 0:
                        q, rep = boot.mean(d[:, 0]); rows.add(q, rep, x=d[:, 0], **k, quantity=f"Rel L2 minus {bn}, draw 0 only")
            rows.add(int((~(nc[p] < NK["newton_tol"])).sum()), model=m, project_from=p, quantity="draws not converged", note=f"of {nc[p].size}")
        names = ("t0", "kmean", "single", "target")
        for i, u in enumerate(names):
            v = F[f"div_{u}"]; q, rep = boot.mean(v); div.add(q, rep, x=v, model=m, quantity="div_rel per frame", field=u, note="value = mean")
            for w in names[i + 1:]:
                d = v - F[f"div_{w}"]
                q, rep = boot.mean(np.abs(d)); div.add(q, rep, x=np.abs(d), model=m, quantity="mean absolute difference per frame", field=f"{u} - {w}")
                q, rep = boot.mean(d); div.add(q, rep, x=d, model=m, quantity="signed difference per frame", field=f"{u} - {w}")
    rows.write(os.path.join(a.out_dir, "h3_timing.csv")); div.write(os.path.join(a.out_dir, "h3_mean-field_div-rel.csv"))
    ms = [label(r) for r in a.run]; ps = [0.0] + sorted(a.project_from) + [1.0]
    fig, axes = new_fig(1, len(ms), figsize=(5.0 * len(ms), 4.0), squeeze=False)
    for ax, m in zip(axes[0], ms):
        for name, col, mk in (("single draws", BLUE, "o"), ("K mean", ORANGE, "s")):
            v = [1e4 * D[m, p, name, "A0u"][0] for p in ps]
            ax.errorbar(ps, v, yerr=err(v, [1e4 * D[m, p, name, "A0u"][1] for p in ps]), color=col, marker=mk, lw=2, ms=6, capsize=3, label=name)
        ax.axhline(0, color=MUTED, lw=1, ls="--"); style(ax); ax.set_xticks(ps)
        ax.set_xticklabels(["0\n(A2')"] + [f"{p:g}" for p in ps[1:-1]] + ["1\n(A3')"])
        ax.set_title(m, color=INK, fontsize=10, loc="left"); ax.set_xlabel("project from t =", color=MUTED, fontsize=9)
    axes[0][0].set_ylabel("Rel L2 minus Euler (x 1e-4), below 0: better", color=INK, fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK)
    save_fig(fig, os.path.join(a.out_dir, "fig_h3_paired-diff_vs_project-from.png"))


# ---------------------------------------------------------------------------------------------------------- H4
def few_summary(a):
    from scripts.pcfm_mechanism_val import steps_file
    Ns = list(a.few_n) + [5, 10, 20, 50, 100]
    Z = {N: np.load(steps_file(a.out_dir if N in a.few_n else os.path.join(a.s9, "e1_steps"), f"A0u:{N}")) for N in Ns}
    z0 = Z[Ns[0]]; n = len(z0["val_index"]); boot, K = Boot(z0["sim_id"], a.boot), int(z0["K"])
    for N, z in Z.items():
        assert np.array_equal(z["val_index"][:n], z0["val_index"]) and int(z["K"]) == K, N
        assert int(z["seed"]) == int(z0["seed"]) and str(z["run"]) == str(z0["run"]), N
    root, rows, Q = lambda v: np.sqrt(np.clip(v, 0, None)), Rows("N", "quantity"), {}
    for N, z in Z.items():
        z = {k: z[k][:n] for k in ("V", "M", "S", "rel_draws", "rel_kmean", "crps", "div_single", "div_target")}
        s2, m2, b2 = boot.mean(z["V"] / z["S"]), boot.mean(z["M"] / z["S"]), boot.mean((z["M"] - z["V"] / K) / z["S"])
        Q[N] = {"Rel L2, single (draw 0)": boot.mean(z["rel_draws"][:, 0]), "Rel L2, K mean": boot.mean(z["rel_kmean"]), "sigma": tuple(map(root, s2)),
                "b": tuple(map(root, b2)), "CRPS": boot.mean(z["crps"]), "relative RMSE of the K mean": tuple(map(root, m2)),
                "spread / error ratio": tuple(np.sqrt((K + 1) / K) * root(s) / root(m) for s, m in zip(s2, m2))}
        for k, (v, rep) in Q[N].items():
            rows.add(v, rep, N=N, quantity=k)
        rows.add(np.median(z["div_single"]), N=N, quantity="div_rel, single (median over frames)")
        rows.add(np.median(z["div_target"]), N=N, quantity="div_rel, target (median over frames)")
    for N in Ns:
        for k in Q[N]:
            if N != 20:
                rows.add(Q[N][k][0] - Q[20][k][0], Q[N][k][1] - Q[20][k][1], N=N, quantity=f"{k}, minus N = 20")
    rows.write(os.path.join(a.out_dir, "h4_few-steps.csv"))
    fig, axes = new_fig(1, 4, figsize=(14.5, 3.7))
    for ax, ks, tt in ((axes[0], ("Rel L2, single (draw 0)", "Rel L2, K mean"), "Rel L2"), (axes[1], ("sigma", "b"), "Spread sigma, error of the mean b"),
                       (axes[2], ("CRPS",), "CRPS"), (axes[3], ("spread / error ratio",), "Spread / error ratio (1 = matching)")):
        for k, col, mk in zip(ks, (BLUE, ORANGE), "os"):
            v = [Q[N][k][0] for N in Ns]
            ax.errorbar(Ns, v, yerr=err(v, [Q[N][k][1] for N in Ns]), color=col, marker=mk, lw=2, ms=5, capsize=2, label=k)
        style(ax); ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels(Ns); ax.minorticks_off(); ax.set_ylim(bottom=0)
        ax.set_xlabel("number of steps N", color=MUTED, fontsize=9); ax.set_title(tt, color=INK, fontsize=10, loc="left")
        if len(ks) > 1:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    axes[3].axhline(1, color=MUTED, lw=1, ls="--")
    save_fig(fig, os.path.join(a.out_dir, "fig_h4_few-steps.png"))


# ---------------------------------------------------------------------------------------------------------- H5
def q_part(w, c, info=None):
    """Q w = w - P w for w (B, T, H, W, 2), physical units, fp64; c = LerayGeometry.ctx (region, dx, dy, s)."""
    import torch
    from fm.leray import leray_project
    u, v = w[..., 0].double(), w[..., 1].double()
    up, vp, i = leray_project(u, v, c["region"], c["dx"], c["dy"], c["s"], return_info=True)
    if not bool(i["converged"].all()):
        raise RuntimeError(f"Leray CG not converged: {int((~i['converged']).sum())} frames")
    if info is not None:
        info.append(float(i["rel_res_true"].max()))
    return torch.stack([u - up, v - vp], -1)


def fit_normal(ql, qm, qy):
    """Per output frame k the sums of the normal equations of |q_y,k - a q_l - b q_m|^2 -> (A (T, 2, 2), rhs (T, 2))."""
    import torch
    d = lambda p, q: (p * q).sum((0, 2, 3, 4))
    ll, lm, mm = (d(p, q).expand(qy.shape[1]) for p, q in ((ql, ql), (ql, qm), (qm, qm)))
    return torch.stack([torch.stack([ll, lm], -1), torch.stack([lm, mm], -1)], -2), torch.stack([d(ql, qy), d(qm, qy)], -1)


def div_fit(a, device):
    """a_k, b_k for both scales from real train (stride --train-stride); also the ids of all train trajectories."""
    import torch
    from fm.leray import LerayGeometry
    from realpdebench.data.fluid_hf_dataset import CylinderHFDataset
    ds = CylinderHFDataset(dataset_name="cylinder", dataset_root=a.data_root, mode="train", dataset_type="real")
    idx = list(range(0, len(ds), a.train_stride))[:a.train_max]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=a.batch_size, shuffle=False, num_workers=12)
    geo, S, i0, t0 = LerayGeometry(a.geometry), {}, 0, time.time()
    for x, y in loader:
        sid = [str(ds._indices[i]["sim_id"]) for i in idx[i0:i0 + len(x)]]; i0 += len(x)
        x, y = x[..., :2].to(device).double(), y[..., :2].to(device).double()
        for sc in ("raw", "vr"):
            c = geo.ctx(sid, device, sc)
            A, r = fit_normal(q_part(x[:, -1:], c), q_part(x.mean(1, keepdim=True), c), q_part(y, c))
            S[sc] = (S[sc][0] + A, S[sc][1] + r) if sc in S else (A, r)
    ab = {f"coef_{sc}": torch.linalg.solve(A, r).cpu().numpy() for sc, (A, r) in S.items()}
    save_npz(os.path.join(a.out_dir, "raw", "div-target_fit.npz"), **ab, train_sims=np.array(sorted({str(e["sim_id"]) for e in ds._indices})),
             n_train=len(idx), stride=a.train_stride, seconds=time.time() - t0)
    print(f"f-fit on {len(idx)} real train samples ({time.time() - t0:.0f}s)", {k: np.round(v[[0, 9, 19]], 3).tolist() for k, v in ab.items()}, flush=True)


def apply_refs(ql, qm, coef):
    """Q f of every reference field from Q f_last, Q f_mean (B, 1, H, W, 2) -> dict of (B, T, H, W, 2)."""
    import torch
    ab = torch.as_tensor(coef, device=ql.device, dtype=torch.float64)
    ql, qm = ql.expand(-1, len(ab), -1, -1, -1), qm.expand(-1, len(ab), -1, -1, -1)
    k = lambda v: v.view(1, -1, 1, 1, 1)
    return {"f0": torch.zeros_like(ql), "f-last": ql, "f-mean": qm, "f-fit": k(ab[:, 0]) * ql + k(ab[:, 1]) * qm}


def div_batch(x, y, qx, qy, qf):
    """Per-sample quantities of predictions x (formulas 1 and 2); norms over u, v, all frames and cells, divided by |y|."""
    n = lambda q: q.flatten(1).norm(dim=1)
    yn, e, qe = n(y), x - y, qx - qy
    o = {"E": n(qe) / yn, "P": n(e - qe) / yn, "rel": n(e) / yn}
    for f, q in qf.items():
        o[f"rel_{f}"] = n(x - qx + q - y) / yn
        want = (o["P"] ** 2 + (n(qy - q) / yn) ** 2).sqrt()
        o[f"check_{f}"] = (o[f"rel_{f}"] - want).abs() / want
    return o


def div_corr(y, last, c):
    """Correlation over Omega of the divergence fields D y_k and D f_last -> (B, T)."""
    from fm.leray import _b, _m, div_op
    om = _m(c["region"], y[..., 0]); cnt = om.sum((-2, -1))

    def centred(q):
        d = div_op(q[..., 0], q[..., 1], om, _b(c["dx"], om), _b(c["dy"], om), _b(c["s"], om))
        return (d - (d.sum((-2, -1)) / cnt)[..., None, None]) * om
    p, l = centred(y), centred(last)
    return (p * l).sum((-2, -1)) / (p.pow(2).sum((-2, -1)) * l.pow(2).sum((-2, -1))).sqrt()


def div_run(a, todo, device):
    import torch
    from fm.leray import LerayGeometry
    from fm.paths import euler_sample
    data, geo = ValSubset(a, device), LerayGeometry(a.geometry)
    coef = np.load(os.path.join(a.out_dir, "raw", "div-target_fit.npz"))
    refs, rec, i0, res, t0 = [], {}, 0, [], time.time()
    for b in data.batches:
        B = len(b["cond"]); sid = data.sim_ids[i0:i0 + B]; i0 += B
        x = data.norm.postprocess(b["xn"], b["xn"])[0][..., :2].double()  # physical input
        y, yn = b["yp"], b["yp"].flatten(1).norm(dim=1)
        last, mean = x[:, -1:], x.mean(1, keepdim=True)
        r, o = dict(last=last, ctx={}, q={}, qy={}), {"rel_copy": rel_l2(last.expand_as(y), y)}
        for sc in ("raw", "vr"):
            c = r["ctx"][sc] = geo.ctx(sid, device, sc)
            r["qy"][sc] = q_part(y, c, res)
            r["q"][sc] = apply_refs(q_part(last, c, res), q_part(mean, c, res), coef[f"coef_{sc}"])
            for k, q in r["q"][sc].items():
                o[f"C_{k}_{sc}"] = (r["qy"][sc] - q).flatten(1).norm(dim=1) / yn
            o[f"corr_{sc}"] = div_corr(y, last, c)
        refs.append(r)
        for k, v in o.items():
            rec.setdefault(k, []).append(v.cpu())
    meta = dict(sim_id=np.array(data.sim_ids), val_index=data.idx, K=a.K, N=a.steps, seed=a.seed)
    save_npz(os.path.join(a.out_dir, "raw", "div-target_refs.npz"), **{k: torch.cat(v) for k, v in rec.items()}, **meta, cg_rel_res_max=max(res))
    print(f"reference fields done, CG relative residual max {max(res):.1e} ({time.time() - t0:.0f}s)", flush=True)
    for run in todo:
        model, step = load_xpred(run, a.ckpt, device)
        g, rec, t0 = torch.Generator(device=device).manual_seed(a.seed), {}, time.time()
        for b, r in zip(data.batches, refs):
            S = [data.phys(b, euler_sample(model, b["cond"], b["shape"], a.steps, generator=g)) for _ in range(a.K)]
            for t, x in (("single", S[0]), ("kmean", torch.stack(S).mean(0))):
                o = {f"rel_beta{q:g}": rel_l2(x + q * (r["last"] - x), b["yp"]) for q in BETAS}
                for sc in ("raw", "vr"):
                    d = div_batch(x, b["yp"], q_part(x, r["ctx"][sc]), r["qy"][sc], r["q"][sc])
                    o.update({(k if k == "rel" else f"{k}_{sc}"): v for k, v in d.items()})
                for k, v in o.items():
                    rec.setdefault(f"{t}_{k}", []).append(v.cpu())
        rec = {k: torch.cat(v) for k, v in rec.items()}
        save_npz(os.path.join(a.out_dir, "raw", f"div-target_{label(run)}.npz"), **rec, **meta, ckpt_step=step, run=run, seconds=time.time() - t0)
        print(f"{label(run)} rel {float(rec['single_rel'].mean()):.6f} formula (2), max relative difference "
              f"{max(float(v.max()) for k, v in rec.items() if '_check_' in k):.1e} ({time.time() - t0:.0f}s)", flush=True)
        del model; torch.cuda.empty_cache()


def div_summary(a):
    R, fit = (np.load(os.path.join(a.out_dir, "raw", f"div-target_{k}.npz")) for k in ("refs", "fit"))
    boot, seen = Boot(R["sim_id"], a.boot), np.isin(R["sim_id"], fit["train_sims"])
    rows, Q = Rows("group", "model", "prediction", "scale", "quantity"), {}

    def add(g, v, **k):
        v = v.astype(np.float64); q, rep = boot.mean(np.where(g, v, np.nan)); rows.add(q, rep, x=v[g], **k)
        return float(q), rep
    for gn, g in {"all": np.ones(len(seen), bool), "trajectory not in train": ~seen}.items():
        if not g.any():
            continue
        k = dict(group=gn, model="-", prediction="-")
        for sc in ("raw", "vr"):
            for f in REFS:
                Q[gn, "C", sc, f] = add(g, R[f"C_{f}_{sc}"], **k, scale=sc, quantity=f"C, {f}")
        add(g, R["rel_copy"], **k, scale="-", quantity="Rel L2, copy of the last input frame")
        for run in a.run:
            m = label(run); z = np.load(os.path.join(a.out_dir, "raw", f"div-target_{m}.npz"))
            assert np.array_equal(z["val_index"], R["val_index"])
            for t in ("single", "kmean"):
                k, x = dict(group=gn, model=m, prediction=t), z[f"{t}_rel"]

                def compare(v, name, sc):
                    add(g, v, **k, scale=sc, quantity=f"Rel L2, {name}"); add(g, v - x, **k, scale=sc, quantity=f"Rel L2 minus x, {name}")
                    add(g, v < x, **k, scale=sc, quantity=f"fraction improved, {name}")
                add(g, x, **k, scale="-", quantity="Rel L2, x")
                for sc in ("raw", "vr"):
                    Q[gn, "E", sc, m, t] = add(g, z[f"{t}_E_{sc}"], **k, scale=sc, quantity="E")
                    add(g, z[f"{t}_P_{sc}"], **k, scale=sc, quantity="|P(x - y)| / |y|")
                    for f in REFS:
                        compare(z[f"{t}_rel_{f}_{sc}"], f, sc)
                        add(g, R[f"C_{f}_{sc}"] < z[f"{t}_E_{sc}"], **k, scale=sc, quantity=f"fraction C < E, {f}")
                for q in BETAS:
                    compare(z[f"{t}_rel_beta{q:g}"], f"beta = {q:g}", "-")
    rows.write(os.path.join(a.out_dir, "h5_div-target.csv"))
    cor = Rows("scale", "output_frame", "quantity")
    for sc in ("raw", "vr"):
        for k in range(T_OUT):
            v = R[f"corr_{sc}"][:, k]; q, rep = boot.mean(v)
            cor.add(q, rep, x=v, scale=sc, output_frame=k + 1, quantity="correlation of D y_k and D f_last over Omega")
            for j, n in enumerate("ab"):
                cor.add(fit[f"coef_{sc}"][k, j], scale=sc, output_frame=k + 1, quantity=f"f-fit coefficient {n}_k")
    cor.write(os.path.join(a.out_dir, "h5_div-correlation_and_fit.csv"))
    fig, axes = new_fig(1, 3, figsize=(14.5, 4.3), gridspec_kw=dict(width_ratios=(1, 1, .9)))
    for ax, sc, tt in ((axes[0], "raw", "v as stored"), (axes[1], "vr", "v / r")):
        v = [Q["all", "C", sc, f][0] for f in REFS]
        ax.bar(range(4), v, width=.55, color=MUTED, alpha=.45, yerr=err(v, [Q["all", "C", sc, f][1] for f in REFS]),
               error_kw=dict(ecolor=INK, elinewidth=1.2, capsize=3), label="cost C of the reference field")
        for run, col in zip(a.run, (BLUE, ORANGE)):
            for t, ls in (("single", "-"), ("kmean", "--")):
                ax.axhline(Q["all", "E", sc, label(run), t][0], color=col, lw=1.8, ls=ls, label=f"E, {label(run)}, {'one draw' if t == 'single' else 'K mean'}")
        style(ax); ax.set_xticks(range(4)); ax.set_xticklabels(REFS)
        ax.set_title(f"{tt}: bars below a line would improve that model", color=INK, fontsize=9.5, loc="left")
    top = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(0, top * 1.35)
    axes[0].set_ylabel("divergence part, relative to |y|", color=INK, fontsize=9); axes[0].legend(frameon=False, fontsize=7.5, labelcolor=INK, ncol=2)
    for sc, col, lab in (("raw", GREEN, "v as stored"), ("vr", YELLOW, "v / r")):
        q = np.quantile(R[f"corr_{sc}"], [.25, .5, .75], axis=0); k = np.arange(1, T_OUT + 1)
        axes[2].fill_between(k, q[0], q[2], color=col, alpha=.18, lw=0); axes[2].plot(k, q[1], color=col, lw=2, label=lab)
    style(axes[2]); axes[2].axhline(0, color=MUTED, lw=1, ls="--"); axes[2].legend(frameon=False, fontsize=8, labelcolor=INK); axes[2].set_xticks([1, 5, 10, 15, 20])
    axes[2].set_xlabel("output frame k", color=MUTED, fontsize=9)
    axes[2].set_title("Correlation of div y_k with div of the last input", color=INK, fontsize=9.5, loc="left")
    save_fig(fig, os.path.join(a.out_dir, "fig_h5_cost-vs-model-error.png"))


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["target", "modes", "timing", "few-steps", "div-target"])
    ap.add_argument("--model", help="target: label for the output names")
    ap.add_argument("--steps-npz"); ap.add_argument("--direction-npz")
    ap.add_argument("--same-tol", type=float, default=0.0, help="largest allowed difference of the Rel L2 of the same draws between two files")
    ap.add_argument("--run", nargs="+", default=[])
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--omega"); ap.add_argument("--geometry"); ap.add_argument("--s9")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=9)
    ap.add_argument("--n-max", type=int, default=None, help="checks only: first n samples of the subset")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-inputs", type=int, default=16, help="modes")
    ap.add_argument("--modes-k", type=int, default=128, help="modes: draws per input")
    ap.add_argument("--n-splits", type=int, default=20, help="modes: random halves (the first one is the main one)")
    ap.add_argument("--project-from", type=float, nargs="+", default=[0.25, 0.45, 0.70], help="timing")
    ap.add_argument("--few-n", type=int, nargs="+", default=[1, 2, 3], help="few-steps")
    ap.add_argument("--train-stride", type=int, default=9, help="div-target: real train samples for f-fit")
    ap.add_argument("--train-max", type=int, default=None, help="checks only")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--data-root", default="/work/b314513067/pi-lfm/data_v2.0.1")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.cmd == "target":
        return target(a)
    need = {"modes": ("run", "omega"), "timing": ("run", "omega", "s9"), "few-steps": ("run", "omega", "s9"),
            "div-target": ("run", "omega", "geometry")}[a.cmd]
    if any(not getattr(a, k) for k in need) or (a.cmd in ("modes", "few-steps") and len(a.run) != 1):
        sys.exit(f"{a.cmd} needs {need} (modes, few-steps: one --run)")
    dev, missing = "cuda:0", lambda f: not os.path.exists(os.path.join(a.out_dir, "raw", f))
    if a.cmd == "modes":
        if missing(f"modes_{label(a.run[0])}.npz"):
            modes_run(a, dev)
        end = modes_summary
    elif a.cmd == "timing":
        todo = timing_todo(a)
        if todo:
            timing_run(a, todo, dev)
        end = timing_summary
    elif a.cmd == "few-steps":
        from scripts.pcfm_mechanism_val import run_steps
        todo = [f"A0u:{n}" for n in a.few_n if missing(f"steps_A0u_N{n}.npz")]
        if todo:
            run_steps(a, todo, dev)
        end = few_summary
    else:
        if missing("div-target_fit.npz"):
            div_fit(a, dev)
        todo = [r for r in a.run if missing(f"div-target_{label(r)}.npz")]
        if todo or missing("div-target_refs.npz"):
            div_run(a, todo, dev)
        end = div_summary
    if not a.no_summary:
        end(a)
    json.dump(vars(a), open(os.path.join(a.out_dir, f"{a.cmd}_args.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
