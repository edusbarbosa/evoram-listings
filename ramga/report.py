"""Terminal/Markdown reports and the GA convergence figure."""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .config import Config


def _star(lo: float, hi: float) -> str:
    return "*" if (lo > 0 or hi < 0) else " "


def print_results(summary, intervals, contrasts, cfg: Config) -> None:
    p = cfg.protocol
    print("\n" + "=" * 78)
    print(f"RESULTS: {p.n_repetitions} repetitions x {p.k_outer} folds (split by shop)")
    print("mean ± sd across repetitions | R² 95% CI = bootstrap of "
          f"{p.n_bootstrap} shops")
    print("=" * 78)
    for name, ms in summary.items():
        r2 = intervals[name]["R2"]
        print(f"{name:40s} R² {np.mean(ms['R2']):+.4f} "
              f"[{r2['ci95'][0]:+.4f}, {r2['ci95'][1]:+.4f}] | "
              f"Spearman {np.mean(ms['Spearman']):+.4f} | "
              f"MAE {np.mean(ms['MAE']):.4f} | RMSE {np.mean(ms['RMSE']):.4f}")
    print("\n" + "=" * 78)
    print("PAIRED CONTRASTS (Δ = A − B, 95% CI by shop bootstrap; '*' = CI excludes 0)")
    print("=" * 78)
    for c in contrasts:
        print(f"\n{c['contrast']}:  {c['A']}  −  {c['B']}")
        for m in ("R2", "Spearman"):
            r = c[m]
            print(f"   Δ{m:9s} {r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                  f"{_star(*r['ci95'])} | P(Δ>0) {r['prob_delta_positive']:.2f}")


def print_network(info: Dict[str, Any], cfg: Config, top_nodes: int = 6) -> None:
    print("\n" + "=" * 78)
    print(f"LEADER NETWORKS OF THE LAST FOLD (top-{cfg.ram_ga.top_k_ensemble} elite, "
          f"Jaccard <= {cfg.ram_ga.max_jaccard_ensemble:.2f})")
    print("=" * 78)
    print(f"training set: {info['n_raw_train']} -> {info['n_purged_train']} after purge")
    for net, rnd in zip(info["networks"], info["networks_random"]):
        print(f"\n[{net['name']}] vocabulary={net['n_words']} nodes={net['n_ram_nodes']} "
              f"elites={net['n_elites']} mean_jaccard={net['mean_jaccard']:.3f}")
        print(f"  inner-CV fitness (MSE of residual): GA leader {net['leader_fit']:.5f} "
              f"| random wiring {rnd['leader_fit']:.5f}")
        for words, table in net["nodes"][:top_nodes]:
            print(f"  node words={words}  table[0:8]={table[:8]}")


def write_markdown(path: str, summary, intervals, contrasts, cfg: Config,
                   n_listings: int, n_shops: int, placebo: bool, words=None) -> None:
    p = cfg.protocol
    L: List[str] = ["# Results\n"]
    if placebo:
        L.append("> **PLACEBO RUN** (scores shuffled). Expected R² ≤ 0.\n")
    L.append(f"{n_listings} listings, {n_shops} shops. {p.n_repetitions} repetitions × "
             f"{p.k_outer}-fold CV, folds split **by shop** (no shop in train and test). "
             f"Confidence intervals: bootstrap over {p.n_bootstrap} shop resamples.\n")
    L += ["## Out-of-sample performance\n",
          "| Model | R² [95% CI] | Spearman | MAE | RMSE |", "|---|---|---|---|---|"]
    for name, ms in summary.items():
        r2 = intervals[name]["R2"]
        L.append(f"| {name} | {np.mean(ms['R2']):+.4f} [{r2['ci95'][0]:+.4f}, {r2['ci95'][1]:+.4f}] "
                 f"| {np.mean(ms['Spearman']):+.4f} | {np.mean(ms['MAE']):.4f} | {np.mean(ms['RMSE']):.4f} |")
    L += ["\n## Paired contrasts (Δ = A − B)\n",
          "| Contrast | ΔR² [95% CI] | ΔSpearman [95% CI] | P(ΔR²>0) |", "|---|---|---|---|"]
    for c in contrasts:
        a, b = c["R2"], c["Spearman"]
        L.append(f"| {c['contrast']} | {a['delta']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}]"
                 f"{_star(*a['ci95'])} | {b['delta']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]"
                 f"{_star(*b['ci95'])} | {a['prob_delta_positive']:.2f} |")
    L.append("\n`*` = interval excludes 0.")
    if words:
        L.append(f"\n## Words wired into the leader nodes (share of {words['n_folds']} folds)\n")
        for name, items in words.items():
            if name == "n_folds":
                continue
            L.append(f"**{name}**: " + ", ".join(f"{w} ({share:.0%})" for w, _, share in items))
            L.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def plot_fitness_history(histories: List[Dict[str, List[float]]], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(dict.fromkeys(k for h in histories for k in h))
    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        curves = np.array([h[name] for h in histories if name in h and h[name]])
        if curves.size == 0:
            continue
        gens = np.arange(1, curves.shape[1] + 1)
        for c in curves:
            ax.plot(gens, c, color="tab:blue", alpha=0.12)
        ax.plot(gens, curves.mean(axis=0), color="tab:red", lw=2, label="mean over folds")
        ax.set_title(f"GA convergence – {name}")
        ax.set_xlabel("generation")
        ax.set_ylabel("best fitness (residual MSE, lower is better)")
        ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
