"""pcfm_followup H4 on the real TEST set (docs/pcfm_xpred/TASK_2026-12-27_pcfm-followup.md Step 4): R6, plain Euler, N = 5 and 10 next
to the existing N = 20. Reads finished evaluations only (scripts/eval_xpred_width.py of leray-xpred 812d7fb); no model is run here.

  python scripts/pcfm_followup_few_steps_test.py --eval S12/eval --bench S12/bench --ref1 REF_nar1_euler20_K8 --ref10 REF_nar10_euler20_K1 \
      --unet-bench bench_unet.json --baselines baselines_used.json --out-dir DIR

--ref1 / --ref10: stored N = 20 results without ".json". --bench holds N5/, N10/, N20/ (N = 20 timed again in the same job).
  h4_test_metrics.csv    the evaluation's own numbers, one row per N and N_ar
  h4_test_paired.csv     per-sample Rel L2 minus N = 20: mean, 95 % CI, median, fraction lower; N_ar = 10 also per round
  h4_test_rounds.csv     N_ar = 10: Rel L2 and median div_rel of every round
  h4_test_time.csv       Rel L2 against time per prediction of 20 frames, single draw and K = 8 mean, with U-Net
  h4_test_spectrum.csv   radial kinetic-energy spectrum (N_ar = 1, first test batch)
  fig_h4_test_*.png
Spread / error ratio = sqrt((K + 1) / K) * rms spread / RMSE of the K mean, both over all test pixels.
Time of the K = 8 mean (P40): 8 draws in one batch, and 8 calls one after the other (8 x the single call).
CI: percentile bootstrap over whole trajectories (sim_id), 2000 resamples. The noise of a sample is the same for every N.
"""
import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.pcfm_followup_val import Rows, new_fig, save_fig  # noqa: E402
from scripts.pcfm_mechanism_val import BLUE, GREEN, INK, MUTED, ORANGE, Boot, style, write_csv  # noqa: E402

NS, COL, MK = (5, 10, 20), {5: BLUE, 10: ORANGE, 20: GREEN}, {5: "o", 10: "s", 20: "^"}
RUN = "R6_xpred_w512"


def main():
    ap = argparse.ArgumentParser()
    for k in ("eval", "bench", "ref1", "ref10", "unet-bench", "baselines", "out-dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    stem = {(n, r): f"{a.eval}/{RUN}_nar{r}_euler{n}_K{8 if r == 1 else 1}" for n in (5, 10) for r in (1, 10)}
    stem.update({(20, 1): a.ref1, (20, 10): a.ref10})
    J = {k: json.load(open(s + ".json")) for k, s in stem.items()}
    Z = {k: np.load(s + "_per_sample.npz") for k, s in stem.items()}
    for (n, r), j in J.items():
        ref = J[20, r]
        assert j["N"] == n and j["N_ar"] == r and j["max_samples"] is None
        assert all(j[q] == ref[q] for q in ("ckpt", "ckpt_step", "K", "noise_seed", "n_samples", "omega", "run", "metric_batch_size")), (n, r)
        assert np.array_equal(Z[n, r]["sim_id"], Z[20, r]["sim_id"]) and np.array_equal(Z[n, r]["region_se_target"], Z[20, r]["region_se_target"])

    # the evaluation's own numbers
    tab = []
    for r in (1, 10):
        for n in NS:
            j = J[n, r]; t = {"N": n, "N_ar": r, "K": j["K"], "n_samples": j["n_samples"]}
            for p in ("single", "kmean") if r == 1 else ("single",):
                t.update({f"{q}_{p}": v for q, v in j[p].items()})
                t[f"div_rel_median_{p}"] = j["divergence"][p]["median_frames"]
            t.update(div_rel_median_target=j["divergence"]["target"]["median_frames"], crps=j["crps"], eval_seconds=j["seconds"])
            if j["spread"]:
                K = j["K"]
                t.update(spread_rms=j["spread"]["rms"], spread_std_mean=j["spread"]["std_mean"],
                         spread_error_ratio=float(np.sqrt((K + 1) / K) * j["spread"]["rms"] / j["kmean"]["rmse"]))
            tab.append(t)
    write_csv(os.path.join(a.out_dir, "h4_test_metrics.csv"), tab, list(dict.fromkeys(k for t in tab for k in t)))

    # paired differences
    rows = Rows("N", "N_ar", "prediction", "round", "quantity")
    for r in (1, 10):
        boot = Boot(Z[20, r]["sim_id"].astype(str), a.boot)
        i = [str(q) for q in Z[20, r]["region_names"]].index("all")
        se = lambda n, t: Z[n, r][f"region_se_{t}"][:, i].sum(-1)  # (samples, rounds)
        T = se(20, "target")
        for p in ("single", "kmean") if r == 1 else ("single",):
            for rd in ["all"] + (list(range(1, 11)) if r == 10 else []):
                pick = (lambda v: v.sum(1)) if rd == "all" else (lambda v: v[:, rd - 1])
                rel = {n: np.sqrt(pick(se(n, p)) / pick(T)) for n in NS}
                key = dict(N_ar=r, prediction=p, round=rd)
                for n in NS:
                    q, rep = boot.mean(rel[n]); rows.add(q, rep, x=rel[n], N=n, quantity="Rel L2", **key)
                if rd == "all":
                    off = max(abs(rel[n].mean() - J[n, r][p]["rel_l2_error"]) for n in NS)
                    print(f"N_ar={r} {p}: per-sample mean vs official Rel L2, max difference {off:.1e}")
                for n in (5, 10):
                    d = rel[n] - rel[20]
                    q, rep = boot.mean(d); rows.add(q, rep, x=d, N=n, quantity="Rel L2 minus N = 20", **key)
                    q, rep = boot.mean((d < 0).astype(float)); rows.add(q, rep, N=n, quantity="fraction lower than N = 20", **key)
    rows.write(os.path.join(a.out_dir, "h4_test_paired.csv"))

    # rounds
    R = [{"N": n, "round": k + 1, "rel_l2": J[n, 10]["per_round"]["single"]["rel_l2"][k],
          "div_rel_median": J[n, 10]["divergence"]["single"]["per_round_median"][k],
          "div_rel_median_target": J[n, 10]["divergence"]["target"]["per_round_median"][k]} for n in NS for k in range(10)]
    write_csv(os.path.join(a.out_dir, "h4_test_rounds.csv"), R, list(R[0]))
    fig, axes = new_fig(1, 2, figsize=(10, 3.9)); x = np.arange(1, 11)
    for n in NS:
        for ax, q in zip(axes, ("rel_l2", "div_rel_median")):
            ax.plot(x, [t[q] for t in R if t["N"] == n], color=COL[n], marker=MK[n], lw=2, ms=6, label=f"N = {n}")
    axes[1].plot(x, [t["div_rel_median_target"] for t in R if t["N"] == 20], color=INK, lw=1.5, ls="--", label="target")
    for ax, tt in zip(axes, ("Rel L2 of every round (one draw)", "Median div_rel of every round")):
        style(ax); ax.set_xticks(x); ax.set_xlabel("rollout round (20 frames each)", color=MUTED, fontsize=9)
        ax.set_title(tt, color=INK, fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    axes[0].set_ylim(bottom=0)
    save_fig(fig, os.path.join(a.out_dir, "fig_h4_test_rollout.png"))

    # accuracy against time
    B = {n: json.load(open(f"{a.bench}/N{n}/bench_{RUN}.json")) for n in NS}
    ub, bl = json.load(open(a.unet_bench)), json.load(open(a.baselines))["baselines_phase4_real"]["unet"]
    assert all(B[n]["N"] == n and B[n]["gpu"] == ub["gpu"] and B[n]["precision"] == ub["precision"] for n in NS)
    tt = []
    for n in NS:
        c1, c8 = B[n]["call_b1_ms"], B[n]["ensemble8_call_ms"]
        for p, how, ms in (("single", "one call", c1), ("K = 8 mean", "8 draws in one batch", c8), ("K = 8 mean", "8 calls one after the other", 8 * c1)):
            tt.append(dict(model="R6", N=n, prediction=p, timing=how, ms=ms, rel_l2=J[n, 1]["single" if p == "single" else "kmean"]["rel_l2_error"],
                           ms_per_sample_b64=B[n]["call_b64_ms_per_sample"] if p == "single" else "", rollout10_ms=B[n]["rollout10_b1_ms"] if p == "single" else ""))
    tt.append(dict(model="U-Net", N="", prediction="deterministic", timing="one call", ms=ub["call_b1_ms"], rel_l2=bl["rel_l2_mean"],
                   ms_per_sample_b64=ub["call_b64_ms_per_sample"], rollout10_ms=ub["rollout10_b1_ms"]))
    for t in tt:
        t.update(ms_over_unet=t["ms"] / ub["call_b1_ms"], rel_l2_minus_unet=t["rel_l2"] - bl["rel_l2_mean"])
    write_csv(os.path.join(a.out_dir, "h4_test_time.csv"), tt, list(tt[0]))
    fig, ax = new_fig(figsize=(6.8, 4.3))
    for (p, how), col, mk, lab in ((("single", "one call"), BLUE, "o", "R6, one draw"),
                                   (("K = 8 mean", "8 draws in one batch"), ORANGE, "s", "R6, mean of 8 draws, one batch"),
                                   (("K = 8 mean", "8 calls one after the other"), GREEN, "^", "R6, mean of 8 draws, one after the other")):
        q = [t for t in tt if (t["prediction"], t["timing"]) == (p, how)]
        ax.plot([t["ms"] for t in q], [t["rel_l2"] for t in q], color=col, marker=mk, lw=1.5, ms=7, label=lab)
        for t in q:
            ax.annotate(f"N = {t['N']}", (t["ms"], t["rel_l2"]), xytext=(0, -16 if mk == "s" else 8), textcoords="offset points", ha="center", fontsize=8, color=INK)
    ax.plot([ub["call_b1_ms"]], [bl["rel_l2_mean"]], color=INK, marker="D", ls="none", ms=7, label="U-Net (3 seeds)")
    style(ax); ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200, 500]); ax.set_xticklabels([10, 20, 50, 100, 200, 500]); ax.minorticks_off()
    ax.set_xlabel("time for one prediction of 20 frames, H100, fp32 (ms)", color=MUTED, fontsize=9); ax.set_ylabel("Rel L2, real test", color=INK, fontsize=9)
    ax.set_title("Accuracy against inference time", color=INK, fontsize=10, loc="left"); ax.margins(y=.15)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    save_fig(fig, os.path.join(a.out_dir, "fig_h4_test_accuracy-vs-time.png"))

    # spectrum
    s0 = J[20, 1]["spectrum"]; k = np.array(s0["k_rad_per_m"]); cols = {"k_rad_per_m": k, "target": np.array(s0["target"])}
    for n in NS:
        s = J[n, 1]["spectrum"]
        assert np.allclose(s["target"], s0["target"], rtol=1e-9) and s["n_frames"] == s0["n_frames"]
        cols.update({f"single_N{n}": np.array(s["single"]), f"kmean_N{n}": np.array(s["kmean"])})
    write_csv(os.path.join(a.out_dir, "h4_test_spectrum.csv"), [{q: float(v[i]) for q, v in cols.items()} for i in range(len(k))], list(cols))
    fig, axes = new_fig(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, p, title in zip(axes, ("single", "kmean"), ("One draw", "Mean of 8 draws")):
        ax.plot(k, cols["target"], color=INK, lw=2, ls="--", label="target")
        for n in NS:
            ax.plot(k, cols[f"{p}_N{n}"], color=COL[n], lw=1.8, label=f"N = {n}")
        style(ax); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("wavenumber |k| (rad/m)", color=MUTED, fontsize=9)
    axes[0].set_ylabel("kinetic-energy spectrum, first test batch", color=INK, fontsize=9); axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    save_fig(fig, os.path.join(a.out_dir, "fig_h4_test_spectrum.png"))
    third = np.array_split(np.arange(len(k)), 3)
    for n in NS:
        print(f"N = {n}: spectrum / target, median over the low, middle, high third of k:",
              {p: [round(float(np.median(cols[f'{p}_N{n}'][q] / cols['target'][q])), 3) for q in third] for p in ("single", "kmean")})
    print("done")


if __name__ == "__main__":
    main()
