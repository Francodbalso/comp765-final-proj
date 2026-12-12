"""Plots of the finetuning results, built from local files only (no wandb server needed).

Inputs, per run folder in `results/` (one per env x finetuning variant):
  config.json                                  run config (env name, variant settings)
  wandb/run-*/run-<id>.wandb                   wandb transaction log of the finetune run
  post_update/<settings>/step_<step>.npz       raw post-update returns per checkpoint

Each `wandb/` folder also holds the run of `post_update_returns.py`; it is ignored (its
statistics are recomputed from the npz files with the same `wmstab.landscape` code).

Outputs go to `plots/` as PNG + PDF, plus tidy CSVs of the plotted numbers in `plots/data/`.

Usage:
  .venv/bin/python scripts/make_plots.py [--results results] [--out plots]
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from wandb.proto import wandb_internal_pb2 as pb  # noqa: E402

from wmstab.landscape import left_tail_probability, summarize  # noqa: E402

# --------------------------------------------------------------------------- variants
# Folder suffix -> (legend label, color, marker). Order = legend/plot order. Colors are the
# first four slots of a CVD-validated categorical palette, in fixed order; markers give a
# second, non-color encoding.
VARIANTS = {
    "ft-direct": ("Direct finetuning", "#257de0", "o"),
    "ft-alg1-real-real_buffer-K500": ("Alg. 1, real rollouts (oracle)", "#f47230", "s"),
    "ft-alg1-wm-real_buffer-K500": ("Alg. 1, frozen real-trained WM", "#00b894", "^"),
    "ft-alg1-wmft1000-real_buffer-K500": ("Alg. 1, sim WM + 1k real finetune", "#f2a600", "D"),
}
ENVS = {"hopper": "Hopper", "walker2d": "Walker2d"}
# Variants shown only in the eval-return plots (1 and 2), left out of every other plot.
EVAL_ONLY = {"ft-alg1-wm-real_buffer-K500"}

# Folders whose wandb/ holds more than one finetune run need the intended one named here.
# hopper wmft1000: two jobs (with and without --rejection.no-revert-critic) started in the
# same second and shared one run directory. 0gsu08zi is the default revert_critic=True job,
# consistent with every other variant. NOTE: the checkpoints on disk (and so post_update/)
# were written last by k2cp8kkc (no-revert-critic), which reached each checkpoint later.
RUN_OVERRIDES = {"hopper_td3_ft-alg1-wmft1000-real_buffer-K500": "0gsu08zi"}
ABLATION = ("hopper_td3_ft-alg1-wmft1000-real_buffer-K500",
            {"0gsu08zi": "revert critic (default)", "k2cp8kkc": "no revert critic"})

CVAR_KEY = "cvar0.1"


# --------------------------------------------------------------------------- wandb log
def wandb_records(path: Path):
    """Yields the raw protobuf records of a `.wandb` file (LevelDB-style log format).

    Layout: a 7-byte file header (":W&B", magic, version), then 32 KiB blocks of chunks with a
    7-byte header (crc32, length, type); FULL=1, FIRST=2, MIDDLE=3, LAST=4. A truncated tail
    (e.g. a job killed mid-write) just ends the iteration.
    """
    data = path.read_bytes()
    if data[:4] != b":W&B":
        raise ValueError(f"{path} is not a wandb transaction log")
    block, pos, buf = 32768, 7, b""
    while pos + 7 <= len(data):
        left = block - pos % block
        if left < 7:  # block trailer padding
            pos += left
            continue
        _, length, kind = struct.unpack("<IHB", data[pos:pos + 7])
        pos += 7
        if kind == 0 and length == 0:  # zero padding to the block end
            pos += left - 7
            continue
        chunk = data[pos:pos + length]
        pos += length
        if len(chunk) < length:
            break
        if kind == 1:
            yield chunk
        elif kind == 2:
            buf = chunk
        elif kind == 3:
            buf += chunk
        elif kind == 4:
            yield buf + chunk
            buf = b""


def wandb_history(path: Path) -> list[dict]:
    rows = []
    for raw in wandb_records(path):
        rec = pb.Record()
        rec.ParseFromString(raw)
        if rec.WhichOneof("record_type") == "history":
            rows.append({(i.key or "/".join(i.nested_key)): json.loads(i.value_json)
                         for i in rec.history.item})
    return rows


def seed_series(history: list[dict], metric: str, num_seeds: int) -> tuple[np.ndarray, np.ndarray]:
    """(steps [T], values [T, num_seeds]) of a per-seed metric logged as `<metric>/seed<i>`."""
    rows = [h for h in history if f"{metric}/seed0" in h]
    steps = np.array([h["_step"] for h in rows])
    vals = np.array([[h.get(f"{metric}/seed{i}", np.nan) for i in range(num_seeds)] for h in rows],
                    dtype=np.float64)
    return steps, vals


def finetune_runs(run_dir: Path) -> dict[str, Path]:
    """run id -> .wandb path, for the wandb runs of finetune.py in `run_dir/wandb`."""
    out = {}
    for d in sorted((run_dir / "wandb").glob("run-*")):
        meta = json.loads((d / "files" / "wandb-metadata.json").read_text())
        if meta.get("program", "").endswith("finetune.py"):
            rid = d.name.rsplit("-", 1)[1]
            out[rid] = d / f"run-{rid}.wandb"
    return out


# --------------------------------------------------------------------------- loading
@dataclass
class Run:
    name: str
    env: str
    variant: str
    num_seeds: int
    wandb_path: Path
    history: list[dict] = field(repr=False, default_factory=list)
    post: dict[int, dict[str, np.ndarray]] = field(repr=False, default_factory=dict)


def load_run(run_dir: Path, ltp_alpha: float = 0.5) -> Run:
    cfg = json.loads((run_dir / "config.json").read_text())
    env, variant = run_dir.name.split("_td3_", 1)
    runs = finetune_runs(run_dir)
    if run_dir.name in RUN_OVERRIDES:
        rid = RUN_OVERRIDES[run_dir.name]
    elif len(runs) == 1:
        rid = next(iter(runs))
    else:
        raise ValueError(f"{run_dir.name}: {len(runs)} finetune runs {list(runs)}; "
                         "name the right one in RUN_OVERRIDES")
    run = Run(run_dir.name, env, variant, cfg["num_seeds"], runs[rid])
    run.history = wandb_history(run.wandb_path)

    stats_fn = jax.jit(jax.vmap(summarize))
    # LTP_alpha = P[0 <= R < alpha * mode(R)]; summarize() fixes alpha=0.5, so recompute it.
    ltp_fn = jax.jit(jax.vmap(lambda r: left_tail_probability(r, alpha=ltp_alpha)))
    for f in sorted(run_dir.glob("post_update/*/step_*.npz")):
        d = np.load(f)
        stats = {k: np.asarray(v, np.float64) for k, v in stats_fn(jnp.asarray(d["post"])).items()}
        stats["ltp"] = np.asarray(ltp_fn(jnp.asarray(d["post"])), np.float64)
        stats["pre_return"] = np.asarray(d["pre"], np.float64)
        stats["post"] = np.asarray(d["post"])
        run.post[int(d["step"])] = stats
    return run


# --------------------------------------------------------------------------- stats
def mean_se(x: np.ndarray, axis: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, standard error and count over seeds (non-finite values dropped)."""
    x = np.where(np.isfinite(x), x, np.nan)
    n = np.sum(np.isfinite(x), axis=axis)
    m = np.nanmean(x, axis=axis)
    se = np.nanstd(x, axis=axis, ddof=1) / np.sqrt(n)
    return m, se, n


# --------------------------------------------------------------------------- style
def setup_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (6.4, 4.0), "figure.dpi": 100, "savefig.dpi": 200,
        "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.labelsize": 10, "axes.labelcolor": "#191919",
        "text.color": "#191919", "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.8,
        "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2.0,
    })


def kfmt(ax) -> None:
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v else "0"))


def top_legend(ax, title: str) -> None:
    """Title, then the legend in two columns between the title and the axes (off the data)."""
    n = len(ax.get_legend_handles_labels()[0])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.8,
              columnspacing=1.4, borderaxespad=0.3)
    ax.set_title(title, pad=8 + 14 * ((n + 1) // 2))


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print(f"[plots] {name}")


# --------------------------------------------------------------------------- plots
def plot_curves(runs: list[Run], metric: str, ylabel: str, title: str, out: Path, name: str,
                ylim=None) -> list[list]:
    fig, ax = plt.subplots()
    rows, ends = [], {}
    for r in runs:
        label, color, _ = VARIANTS[r.variant]
        steps, vals = seed_series(r.history, metric, r.num_seeds)
        if not len(steps):
            continue
        ends[label] = int(steps.max())
        m, se, n = mean_se(vals)
        ax.plot(steps, m, color=color, label=label)
        ax.fill_between(steps, m - se, m + se, color=color, alpha=0.18, linewidth=0)
        rows += [[r.env, r.variant, int(s), a, b, int(c)] for s, a, b, c in zip(steps, m, se, n)]
    ax.set(xlabel="Finetuning environment steps", ylabel=ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    kfmt(ax)
    top_legend(ax, title)
    foot = f"mean ± 1 s.e. over {runs[0].num_seeds} seeds"
    full = max(ends.values(), default=0)
    for label, end in ends.items():
        if end < full:
            foot += f"\n{label}: job stopped at {end // 1000}k steps"
    ax.text(1.0, -0.16, foot, transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color="#666666")
    save(fig, out, name)
    return rows


def plot_checkpoints(runs: list[Run], stat: str, ylabel: str, title: str, out: Path, name: str,
                     ylim=None, note: str | None = None) -> list[list]:
    fig, ax = plt.subplots()
    rows, plotted = [], [r for r in runs if r.post]
    if not plotted:
        plt.close(fig)
        return rows
    all_steps = sorted({s for r in plotted for s in r.post})
    gap = np.diff(all_steps).min() if len(all_steps) > 1 else 1.0
    width = 0.06 * gap  # dodge so error bars do not overlap
    for j, r in enumerate(plotted):
        label, color, marker = VARIANTS[r.variant]
        steps = sorted(r.post)
        m, se, n = zip(*(mean_se(r.post[s][stat]) for s in steps))
        x = np.array(steps) + (j - (len(plotted) - 1) / 2) * width
        ax.errorbar(x, m, yerr=se, color=color, marker=marker, markersize=7, linewidth=1.5,
                    capsize=3.5, elinewidth=1.5, label=label,
                    markeredgecolor="white", markeredgewidth=1.2)
        rows += [[r.env, r.variant, s, a, b, int(c)] for s, a, b, c in zip(steps, m, se, n)]
    ax.set(xlabel="Finetuning checkpoint (environment steps)", ylabel=ylabel)
    ax.set_xticks(all_steps)
    if ylim:
        ax.set_ylim(*ylim)
    kfmt(ax)
    top_legend(ax, title)
    foot = f"mean ± 1 s.e. over {plotted[0].num_seeds} seeds; 1000 post-update samples per seed"
    missing = [VARIANTS[r.variant][0] for r in runs if not r.post]
    if missing:
        foot += f"\nno post-update data: {', '.join(missing)}"
    if note:
        foot += f"\n{note}"
    ax.text(1.0, -0.16, foot, transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color="#666666")
    save(fig, out, name)
    return rows


def plot_tail_ecdf(runs: list[Run], step: int, title: str, out: Path, name: str,
                   note: str | None = None) -> None:
    """ECDF of all post-update returns (pooled over seeds) at one checkpoint."""
    fig, ax = plt.subplots()
    for r in runs:
        if step not in r.post:
            continue
        label, color, _ = VARIANTS[r.variant]
        x = np.sort(r.post[step]["post"].ravel())
        x = x[np.isfinite(x)]
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, label=label)
    ax.set(xlabel="Post-update return", ylabel="Fraction of updates with return ≤ x")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="both")
    top_legend(ax, title)
    foot = "all seeds pooled; 1000 single-update samples per seed"
    if note:
        foot += f"\n{note}"
    ax.text(1.0, -0.16, foot,
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#666666")
    save(fig, out, name)


def plot_ablation(results: Path, out: Path) -> None:
    folder, jobs = ABLATION
    run_dir = results / folder
    if not run_dir.exists():
        return
    runs = finetune_runs(run_dir)
    fig, ax = plt.subplots()
    for (rid, label), color in zip(jobs.items(), ("#257de0", "#f47230")):
        if rid not in runs:
            continue
        steps, vals = seed_series(wandb_history(runs[rid]), "eval/return", 20)
        m, se, _ = mean_se(vals)
        ax.plot(steps, m, color=color, label=label)
        ax.fill_between(steps, m - se, m + se, color=color, alpha=0.18, linewidth=0)
    ax.set(xlabel="Finetuning environment steps", ylabel="Eval mean return")
    kfmt(ax)
    top_legend(ax, "Hopper, Alg. 1 sim WM + 1k real finetune: critic revert")
    ax.text(1.0, -0.16, "mean ± 1 s.e. over 20 seeds", transform=ax.transAxes, ha="right",
            va="top", fontsize=8, color="#666666")
    save(fig, out, "extra_hopper_wmft1000_revert_critic_ablation")


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("plots"))
    p.add_argument("--ltp-alpha", type=float, default=0.8,
                   help="alpha of LTP_alpha = P[0 <= R < alpha * mode(R)] (paper default 0.5)")
    args = p.parse_args()
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    setup_style()

    order = list(VARIANTS)
    runs = [load_run(d.parent, args.ltp_alpha) for d in sorted(args.results.glob("*/config.json"))]
    runs = [r for r in runs if r.variant in VARIANTS and r.env in ENVS]
    by_env = {e: sorted([r for r in runs if r.env == e], key=lambda r: order.index(r.variant))
              for e in ENVS}
    hopper_note = ("sim WM + 1k real finetune: checkpoints on disk are likely from its "
                   "no-revert-critic job (shared run dir)")

    header = ["env", "variant", "step", "mean", "se", "n_seeds"]
    csvs = {k: [] for k in ("eval_return", "post_cvar", "post_ltp", "post_mean",
                            "accept_rate")}
    for i, (env, env_runs) in enumerate(by_env.items()):
        if not env_runs:
            continue
        title, note = ENVS[env], hopper_note if env == "hopper" else None
        # Requested plots: 1/2 eval return, 3/4 CVaR, 5/6 LTP.
        csvs["eval_return"] += plot_curves(
            env_runs, "eval/return", "Eval mean return", f"{title}: evaluation return",
            args.out, f"{i + 1}_{env}_eval_return")
        env_runs = [r for r in env_runs if r.variant not in EVAL_ONLY]  # every other plot
        csvs["post_cvar"] += plot_checkpoints(
            env_runs, CVAR_KEY, "Post-update CVaR$_{0.1}$ of return",
            f"{title}: post-update CVaR$_{{0.1}}$", args.out, f"{3 + i}_{env}_post_update_cvar",
            note=note)
        csvs["post_ltp"] += plot_checkpoints(
            env_runs, "ltp", f"Left-tail probability (LTP$_{{{args.ltp_alpha:g}}}$)",
            f"{title}: post-update LTP$_{{{args.ltp_alpha:g}}}$", args.out,
            f"{5 + i}_{env}_post_update_ltp", ylim=(0, None), note=note)
        # Extras.
        csvs["post_mean"] += plot_checkpoints(
            env_runs, "mean", "Mean post-update return", f"{title}: mean post-update return",
            args.out, f"extra_{env}_post_update_mean", note=note)
        csvs["accept_rate"] += plot_curves(
            [r for r in env_runs if r.variant != "ft-direct"], "reject/accept_rate",
            "Fraction of Alg. 1 checks accepted", f"{title}: Alg. 1 acceptance rate (cumulative)",
            args.out, f"extra_{env}_alg1_accept_rate", ylim=(0, None))
        last = max((max(r.post) for r in env_runs if r.post), default=None)
        if last is not None:
            plot_tail_ecdf(env_runs, last, f"{title}: post-update returns at {last // 1000}k",
                           args.out, f"extra_{env}_post_update_ecdf_{last // 1000}k", note=note)
    plot_ablation(args.results, args.out)

    for k, rows in csvs.items():
        write_csv(args.out / "data" / f"{k}.csv", header, rows)
    print(f"[plots] wrote {args.out}/ and {args.out}/data/*.csv")


if __name__ == "__main__":
    main()
