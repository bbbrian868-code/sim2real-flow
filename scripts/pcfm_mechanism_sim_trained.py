"""pcfm_mechanism E3 (docs/pcfm_xpred/TASK_2026-12-27_pcfm-mechanism.md Step 4, DECISIONS P35): R6num (numerical-trained) on the
real test set with the implied-noise retreat, from existing evaluations; no model is run here.

  python scripts/pcfm_mechanism_sim_trained.py persistence --out PERS.npz
  python scripts/pcfm_mechanism_sim_trained.py summarize --s6-eval S6/eval --leray-eval LERAY/S4_eval-nar1 \
      --persistence PERS.npz --out-dir DIR

persistence: per-sample Rel L2 (physical units, u and v, all 20 frames) of copying the last input frame; also the per-sample
squared norm of the target, used to check the sample order against the stored evaluations.
summarize: A0-A3 = pcfm_xpred S6 (initial-noise retreat for A1-A3); A2', A3' and the A0 rerun with per-sample squared errors
= leray_xpred S4 (all: N_ar = 1, K = 8, N = 20, seed 1234, same noise per sample). The A0 rerun must equal the S6 A0.
  sim-trained_implied-noise.csv  one row per sampler (evaluation's own numbers) + persistence
  paired.csv                     per-sample Rel L2 differences (single = draw 0, K = 8 mean): mean, median, 95 % CI, fraction
                                 improved; Spearman correlation with the A0 constraint residual of draw 0 per sample and per
                                 trajectory mean
  fig5_paired-diff_vs_A0-residual.png
CI: percentile bootstrap over whole trajectories (sim_id), 2000 resamples (scripts/pcfm_mechanism_val.Boot).
"""
import argparse, csv, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.pcfm_mechanism_val import Boot, GRID, GREEN, INK, MUTED, YELLOW, ci, style, write_csv  # noqa: E402

RUN = "R6num_xpred_w512_nar1"


def persistence(a):
    import torch
    from pilfm.official_eval import Env
    env = Env(a.data_root, need_test=True)
    loader = torch.utils.data.DataLoader(env.test, batch_size=64, shuffle=False, num_workers=12)
    rel, tt = [], []
    for x, y in loader:
        p, t = x[:, -1:, ..., :2].double(), y[..., :2].double()
        s = t.pow(2).flatten(1).sum(1)
        rel.append(((p - t).pow(2).flatten(1).sum(1) / s).sqrt()); tt.append(s)
    np.savez(a.out, rel_l2=torch.cat(rel).numpy(), target_sq=torch.cat(tt).numpy(),
             sim_id=np.array([str(e["sim_id"]) for e in env.test._indices]))
    print("persistence mean Rel L2", float(torch.cat(rel).mean()), "n", len(torch.cat(rel)))


def rank(v):
    from scipy.stats import rankdata
    return rankdata(v)


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def summarize(a):
    files = {"A0": f"{a.s6_eval}/{RUN}_euler20_K8", "A1": f"{a.s6_eval}/{RUN}_interp20_K8", "A2": f"{a.s6_eval}/{RUN}_pcfm20_K8",
             "A3": f"{a.s6_eval}/{RUN}_final_only20_K8", "A2'": f"{a.leray_eval}/eval/{RUN}_pcfm-implied20_K8",
             "A3'": f"{a.leray_eval}/eval/{RUN}_final_only-implied20_K8"}
    rerun = f"{a.leray_eval}/rerun/{RUN}_euler20_K8"
    J = {k: json.load(open(f + ".json")) for k, f in files.items()}
    re = json.load(open(rerun + ".json"))
    keys = ("ckpt_step", "N", "K", "N_ar", "noise_seed", "n_samples", "omega", "run")
    for k, j in J.items():
        assert all(j[q] == re[q] for q in keys), k
    assert re["single"] == J["A0"]["single"] and re["kmean"] == J["A0"]["kmean"], "A0 rerun differs from S6"
    os.makedirs(a.out_dir, exist_ok=True)

    Z = {"A0": np.load(rerun + "_per_sample.npz"), **{k: np.load(files[k] + "_per_sample.npz") for k in ("A2'", "A3'")}}
    P = np.load(a.persistence)
    z0 = Z["A0"]; sid = z0["sim_id"].astype(str)
    i = [str(q) for q in z0["region_names"]].index("all")
    T = z0["region_se_target"][:, i].sum((1, 2))
    assert np.array_equal(sid, P["sim_id"]) and all(np.array_equal(z["sim_id"].astype(str), sid) for z in Z.values())
    tdiff = float(np.abs(P["target_sq"] / T - 1).max())
    assert tdiff < 1e-3, f"target norms differ: {tdiff}"
    assert np.array_equal(z0["h_norm_single"], np.load(files["A0"] + "_per_sample.npz")["h_norm_single"])
    rel = {(k, t): np.sqrt(z[f"region_se_{t}"][:, i].sum((1, 2)) / T) for k, z in Z.items() for t in ("single", "kmean")}
    off = max(abs(rel[k, t].mean() - (re if k == "A0" else J[k])[t]["rel_l2_error"]) for k, t in rel)
    print(f"target norm max rel diff {tdiff:.2e}; per-sample mean vs official Rel L2 max diff {off:.2e}")
    res = z0["h_norm_single"]
    boot = Boot(sid, a.boot)
    members = [np.flatnonzero(boot.inv == u) for u in range(len(boot.u))]
    traj = lambda v: np.bincount(boot.inv, v) / np.bincount(boot.inv)
    rows = []
    cols = ["comparison", "prediction", "quantity", "value", "ci_lo", "ci_hi", "median", "fraction_improved", "fraction_ci_lo",
            "fraction_ci_hi", "n"]
    paired = {}
    for t in ("single", "kmean"):
        for na, nb in (("A2'", "A0"), ("A3'", "A0"), ("A2'", "A3'"), ("A0", "copy"), ("A2'", "copy"), ("A3'", "copy")):
            d = rel[na, t] - (P["rel_l2"] if nb == "copy" else rel[nb, t])
            m, r = boot.mean(d); f, fr = boot.mean((d < 0).astype(float)); lo, hi = ci(r); flo, fhi = ci(fr)
            rows.append(dict(comparison=f"{na} - {'copy of last frame' if nb == 'copy' else nb}", prediction=t, quantity="Rel L2 difference",
                             value=float(m), ci_lo=lo, ci_hi=hi, median=float(np.median(d)), fraction_improved=float(f),
                             fraction_ci_lo=flo, fraction_ci_hi=fhi, n=len(d)))
            if nb == "A0":
                paired[na, t] = (m, lo, hi, f, d)
                reps = [np.concatenate([members[u] for u in np.repeat(np.arange(len(members)), w.astype(int))]) for w in boot.w]
                lo, hi = ci(np.array([spearman(d[q], res[q]) for q in reps]))
                rows.append(dict(comparison=f"{na} - A0", prediction=t, quantity="Spearman with A0 residual, per sample",
                                 value=spearman(d, res), ci_lo=lo, ci_hi=hi, n=len(d)))
                dt, rt = traj(d), traj(res)
                idx = [np.repeat(np.arange(len(dt)), w.astype(int)) for w in boot.w]
                lo, hi = ci(np.array([spearman(dt[q], rt[q]) for q in idx]))
                rows.append(dict(comparison=f"{na} - A0", prediction=t, quantity="Spearman with A0 residual, trajectory means",
                                 value=spearman(dt, rt), ci_lo=lo, ci_hi=hi, n=len(dt)))
    # by quarter of the A0 residual (draw 0)
    qe = np.quantile(res, [0, .25, .5, .75, 1]); qi = np.clip(np.searchsorted(qe, res, side="right") - 1, 0, 3)
    for na in ("A2'", "A3'"):
        for q in range(4):
            d = np.where(qi == q, paired[na, "single"][4], np.nan)
            m, r = boot.mean(d); f, fr = boot.mean(np.where(qi == q, d < 0, np.nan).astype(float)); lo, hi = ci(r); flo, fhi = ci(fr)
            rows.append(dict(comparison=f"{na} - A0", prediction="single", value=float(m), ci_lo=lo, ci_hi=hi,
                             quantity=f"Rel L2 difference, A0 residual quarter {q + 1} [{qe[q]:.3f}, {qe[q + 1]:.3f}]",
                             median=float(np.nanmedian(d)), fraction_improved=float(f), fraction_ci_lo=flo, fraction_ci_hi=fhi,
                             n=int((qi == q).sum())))
    write_csv(os.path.join(a.out_dir, "paired.csv"), rows, cols)

    lab = {"A0": "A0 Euler", "A1": "A1 no constraint, initial noise", "A2": "A2 project every step, initial noise",
           "A3": "A3 project at the end, initial noise", "A2'": "A2' project every step, implied noise",
           "A3'": "A3' project at the end, implied noise"}
    tab = []
    for k, j in J.items():
        cr, sd = j["constraint_residual"], j.get("sampler_diagnostics") or {}
        r = dict(model="R6num (numerical)", sampler=lab[k], source=os.path.relpath(files[k], a.root) + ".json", n_samples=j["n_samples"],
                 rel_l2_single=j["single"]["rel_l2_error"], rel_l2_kmean=j["kmean"]["rel_l2_error"], rmse_single=j["single"]["rmse"],
                 rmse_kmean=j["kmean"]["rmse"], r2_single=j["single"]["r2"], r2_kmean=j["kmean"]["r2"], crps=j["crps"],
                 spread_std_mean=j["spread"]["std_mean"], div_rel_target_median=j["divergence"]["target"]["median_frames"],
                 div_rel_single_median=j["divergence"]["single"]["median_frames"], div_rel_kmean_median=j["divergence"]["kmean"]["median_frames"],
                 residual_single_median=cr["single"]["norm"]["median"], residual_single_max=cr["single"]["norm"]["max"],
                 residual_kmean_median=cr["kmean"]["norm"]["median"], residual_target_median=cr["target"]["norm"]["median"],
                 sampler_final_residual_max=(sd.get("final_h_norm") or {}).get("max"), not_converged=sd.get("not_converged"), nan=sd.get("nan"),
                 eval_seconds=j["seconds"])
        for t in ("single", "kmean"):
            if (k, t) in paired:
                m, lo, hi, f, _ = paired[k, t]
                r.update({f"diff_vs_A0_{t}": float(m), f"diff_vs_A0_{t}_ci_lo": lo, f"diff_vs_A0_{t}_ci_hi": hi, f"fraction_improved_{t}": float(f)})
        tab.append({q: ("" if v is None else v) for q, v in r.items()})
    tab.append(dict(model="-", sampler="copy of the last input frame", source="scripts/pcfm_mechanism_sim_trained.py persistence",
                    n_samples=len(sid), rel_l2_single=float(P["rel_l2"].mean())))
    write_csv(os.path.join(a.out_dir, "sim-trained_implied-noise.csv"), tab, max((list(r) for r in tab), key=len))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, na, col, tt in ((axes[0], "A2'", GREEN, "A2'  project every step"), (axes[1], "A3'", YELLOW, "A3'  project at the end only")):
        d = 1e3 * paired[na, "single"][4]
        ax.scatter(res, d, s=7, color=col, alpha=.35, lw=0, label="one test sample" if na == "A2'" else None)
        e = np.quantile(res, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(e, res, side="right") - 1, 0, 9)
        q = np.array([np.quantile(d[b == k], [.25, .5, .75]) for k in range(10)]); xm = [np.median(res[b == k]) for k in range(10)]
        ax.errorbar(xm, q[:, 1], yerr=[q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], color=INK, lw=1.6, marker="o", ms=5, mec="white", elinewidth=1.2, capsize=2)
        ax.axhline(0, color=MUTED, lw=1, ls="--"); style(ax)
        ax.set_title(tt, color=INK, fontsize=10, loc="left"); ax.set_xlabel("constraint residual |h| of the A0 sample", color=MUTED, fontsize=9)
    axes[0].set_ylabel("Rel L2 difference to A0 (x 1e-3)", color=INK, fontsize=9)
    h = [plt.Line2D([], [], color=GREEN, marker="o", ls="none", ms=4), plt.Line2D([], [], color=YELLOW, marker="o", ls="none", ms=4),
         plt.Line2D([], [], color=INK, marker="o", lw=1.6, ms=5)]
    fig.legend(h, ["A2' sample", "A3' sample", "median and quartiles per tenth of the samples (below 0: better than A0)"], loc="lower center",
               ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(os.path.join(a.out_dir, "fig5_paired-diff_vs_A0-residual.png"), dpi=150)
    for r in rows:
        print({k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["persistence", "summarize"])
    ap.add_argument("--out"); ap.add_argument("--out-dir"); ap.add_argument("--s6-eval"); ap.add_argument("--leray-eval")
    ap.add_argument("--persistence"); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--root", default="/work/b314513067/pi-lfm/results/fm")
    ap.add_argument("--data-root", default="/work/b314513067/pi-lfm/data_v2.0.1")
    a = ap.parse_args()
    (persistence if a.cmd == "persistence" else summarize)(a)


if __name__ == "__main__":
    main()
