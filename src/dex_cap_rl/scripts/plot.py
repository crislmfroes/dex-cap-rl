from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _load_trainer_log_history(run_dir: Path) -> list[dict[str, Any]]:
    """Load TRL/HF Trainer log_history from a run dir or checkpoint dir."""
    run_dir = Path(run_dir)
    candidates = [
        run_dir / "trainer_state.json",
        run_dir / "training_logs.json",
    ]
    # If a run root was passed, prefer the latest checkpoint's trainer_state.
    ckpts = sorted(
        [p for p in run_dir.glob("checkpoint-*/trainer_state.json") if p.is_file()],
        key=lambda p: int(p.parent.name.split("-")[-1]) if p.parent.name.split("-")[-1].isdigit() else -1,
    )
    if ckpts:
        candidates.insert(0, ckpts[-1])

    for p in candidates:
        if p.is_file():
            data = json.loads(p.read_text())
            if isinstance(data, dict) and isinstance(data.get("log_history"), list):
                return data["log_history"]
            if isinstance(data, list):
                return data
    raise FileNotFoundError(
        f"No trainer_state.json/log_history found in {run_dir} (or its checkpoints)."
    )


def _extract_series(log_history: list[dict[str, Any]], metric: str) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for row in log_history:
        if metric not in row:
            continue
        x = row.get("step", row.get("global_step"))
        if x is None:
            continue
        y = row[metric]
        if y is None:
            continue
        try:
            xs.append(float(x))
            ys.append(float(y))
        except Exception:
            continue
    return xs, ys


def _available_numeric_metrics(log_history: list[dict[str, Any]]) -> list[str]:
    keys: set[str] = set()
    for row in log_history:
        for k, v in row.items():
            if k in {"step", "epoch"}:
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                keys.add(k)
    return sorted(keys)


def _resolve_metric(log_history: list[dict[str, Any]], requested: str) -> str:
    if any(requested in row for row in log_history):
        return requested
    aliases = {
        "reward": ["reward", "rewards/ProgramReward/mean", "train/reward", "eval/reward"],
        "loss": ["loss", "train/loss"],
        "kl": ["kl", "train/kl"],
    }
    for alias in aliases.get(requested, []):
        if any(alias in row for row in log_history):
            return alias
    available = _available_numeric_metrics(log_history)
    raise KeyError(f"Metric '{requested}' not found. Available metrics include: {available[:30]}")


def parse_run_spec(spec: str) -> tuple[str, Path]:
    """Parse NAME=PATH or PATH=NAME or PATH. Returns (name, path)."""
    if "=" in spec:
        left, right = spec.split("=", 1)
        left_p, right_p = Path(left), Path(right)
        # Heuristic: whichever exists is the path.
        if left_p.exists() and not right_p.exists():
            return right, left_p
        if right_p.exists() and not left_p.exists():
            return left, right_p
        # Fallback: NAME=PATH
        return left, right_p
    p = Path(spec)
    return p.name, p


def cmd_training(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    runs = [parse_run_spec(s) for s in args.run]
    if not runs:
        raise SystemExit("Provide at least one --run NAME=PATH")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    plotted = 0
    for name, path in runs:
        history = _load_trainer_log_history(path)
        metric = _resolve_metric(history, args.metric)
        xs, ys = _extract_series(history, metric)
        if not xs:
            print(f"Warning: no points for {name} ({metric})")
            continue
        if args.smooth and args.smooth > 1:
            w = int(args.smooth)
            ys_s = np.convolve(ys, np.ones(w) / w, mode="valid")
            xs_s = xs[w - 1 :]
            ax.plot(xs_s, ys_s, label=name, linewidth=2)
            if args.show_raw:
                ax.plot(xs, ys, alpha=0.25, linewidth=1)
        else:
            ax.plot(xs, ys, label=name, linewidth=2)
        plotted += 1

    if plotted == 0:
        raise SystemExit("Nothing plotted (no matching metric points found).")

    ax.set_xlabel(args.xlabel or "Step")
    ax.set_ylabel(args.ylabel or args.metric)
    ax.set_title(args.title or f"Training {args.metric}")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    if args.csv:
        # Also export a merged CSV for reproducibility.
        csv_path = out.with_suffix(".csv")
        rows = []
        for name, path in runs:
            history = _load_trainer_log_history(path)
            metric = _resolve_metric(history, args.metric)
            xs, ys = _extract_series(history, metric)
            for x, y in zip(xs, ys):
                rows.append({"run": name, "step": x, "metric": args.metric, "resolved_metric": metric, "value": y})
        import csv

        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["run", "step", "metric", "resolved_metric", "value"])
            w.writeheader()
            w.writerows(rows)
        print(f"Saved CSV: {csv_path}")
    print(f"Saved plot: {out}")
    if args.show:
        plt.show()
    plt.close(fig)


def _load_eval_summary(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    p = run_dir / "summary.json"
    if not p.is_file():
        # maybe they passed the summary.json directly
        if run_dir.is_file() and run_dir.name.endswith(".json"):
            p = run_dir
        else:
            raise FileNotFoundError(f"No summary.json found in {run_dir}")
    return json.loads(p.read_text())


def cmd_eval(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    runs = [parse_run_spec(s) for s in args.run]
    if not runs:
        raise SystemExit("Provide at least one --run NAME=PATH")

    names: list[str] = []
    rates: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    means: list[float] = []

    for name, path in runs:
        s = _load_eval_summary(path)
        names.append(name)
        rate = float(s.get("success_rate", 0.0))
        low = float(s.get("success_rate_ci95_low", rate))
        high = float(s.get("success_rate_ci95_high", rate))
        rates.append(rate)
        lows.append(low)
        highs.append(high)
        means.append(float(s.get("mean_reward", 0.0) or 0.0))

    x = np.arange(len(names))
    yerr = np.array([np.array(rates) - np.array(lows), np.array(highs) - np.array(rates)])

    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(names) + 2), 4.5))
    bars = ax.bar(x, rates, yerr=yerr, capsize=5, alpha=0.85, color="#4C78A8", edgecolor="#2f4b6a")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15 if len(names) > 3 else 0, ha="right" if len(names) > 3 else "center")
    y_top = max(1.0, max(highs) * 1.35 + 0.08) if highs else 1.0
    y_top = min(1.25, max(1.05, y_top))
    ax.set_ylim(0, y_top)
    ax.set_ylabel("Success rate")
    ax.set_title(args.title or "Evaluation success rate (95% CI)")
    ax.grid(True, axis="y", alpha=0.25)

    # Annotate values.
    for i, (r, lo, hi) in enumerate(zip(rates, lows, highs)):
        y = hi + (0.03 * y_top)
        y = min(y, y_top - 0.01)
        ax.text(i, y, f"{r:.2%}\n[{lo:.2%}, {hi:.2%}]", ha="center", va="bottom", fontsize=8, clip_on=False)

    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")

    if args.csv:
        csv_path = out.with_suffix(".csv")
        import csv

        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "run", "success_rate", "ci95_low", "ci95_high", "mean_reward", "episodes", "successes", "path"
                ],
            )
            w.writeheader()
            for (name, path), r, lo, hi, m in zip(runs, rates, lows, highs, means):
                s = _load_eval_summary(path)
                w.writerow(
                    {
                        "run": name,
                        "success_rate": r,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "mean_reward": m,
                        "episodes": s.get("episodes"),
                        "successes": s.get("successes"),
                        "path": str(path),
                    }
                )
        print(f"Saved CSV: {csv_path}")

    print(f"Saved plot: {out}")
    if args.show:
        plt.show()
    plt.close(fig)


def cmd_eval_reward(args: argparse.Namespace) -> None:
    """Bar chart of mean episode reward from eval summary.json files."""
    import matplotlib.pyplot as plt

    runs = [parse_run_spec(s) for s in args.run]
    if not runs:
        raise SystemExit("Provide at least one --run NAME=PATH")

    names = []
    means = []
    stds = []
    for name, path in runs:
        s = _load_eval_summary(path)
        names.append(name)
        means.append(float(s.get("mean_reward", 0.0) or 0.0))
        stds.append(float(s.get("std_reward", 0.0) or 0.0))

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(names) + 2), 4.2))
    ax.bar(x, means, yerr=stds, capsize=5, alpha=0.85, color="#72B7B2", edgecolor="#3f7a76")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15 if len(names) > 3 else 0, ha="right" if len(names) > 3 else "center")
    ax.set_ylabel("Mean reward")
    ax.set_title(args.title or "Evaluation mean reward")
    ax.grid(True, axis="y", alpha=0.25)
    for i, (m, sd) in enumerate(zip(means, stds)):
        ax.text(i, m + sd + 0.01, f"{m:.3f}±{sd:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved plot: {out}")
    if args.show:
        plt.show()
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot dex-cap-rl training/eval results for reports/thesis.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("training", help="Plot training metric curves from TRL trainer_state.json logs.")
    pt.add_argument("--run", action="append", default=[], help="Run spec as NAME=PATH or PATH=NAME (repeatable). Path can be run dir or checkpoint dir.")
    pt.add_argument("--metric", default="reward", help="Metric name (default: reward). Auto-resolves common aliases.")
    pt.add_argument("--out", default="plots/training.png", help="Output image path.")
    pt.add_argument("--title", default=None)
    pt.add_argument("--xlabel", default=None)
    pt.add_argument("--ylabel", default=None)
    pt.add_argument("--smooth", type=int, default=0, help="Moving-average window (in log points). 0 disables.")
    pt.add_argument("--show-raw", action="store_true", help="When smoothing, also show faint raw curve.")
    pt.add_argument("--dpi", type=int, default=200)
    pt.add_argument("--csv", action="store_true", help="Also export plotted data as CSV next to image.")
    pt.add_argument("--show", action="store_true")
    pt.set_defaults(func=cmd_training)

    pe = sub.add_parser("eval", help="Plot eval success rates (with 95%% CI) from summary.json dirs.")
    pe.add_argument("--run", action="append", default=[], help="Run spec as NAME=PATH or PATH=NAME (repeatable).")
    pe.add_argument("--out", default="plots/eval_success.png")
    pe.add_argument("--title", default=None)
    pe.add_argument("--dpi", type=int, default=200)
    pe.add_argument("--csv", action="store_true")
    pe.add_argument("--show", action="store_true")
    pe.set_defaults(func=cmd_eval)

    per = sub.add_parser("eval-reward", help="Plot mean reward from eval summary.json dirs.")
    per.add_argument("--run", action="append", default=[], help="Run spec as NAME=PATH or PATH=NAME (repeatable).")
    per.add_argument("--out", default="plots/eval_reward.png")
    per.add_argument("--title", default=None)
    per.add_argument("--dpi", type=int, default=200)
    per.add_argument("--show", action="store_true")
    per.set_defaults(func=cmd_eval_reward)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
