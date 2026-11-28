#!/usr/bin/env python3
"""Training/validation loss curves (CSV + PNG) from a lerobot-train log (evidence for rubric step 5).

    plot_training.py evidence/05_training/act_spiderpi_stand.log evidence/05_training/act_spiderpi_stand_curves.png
"""
import re
import sys

STEP = re.compile(r"step:\s*([\d.]+)([KMB]?)")
LOSS = re.compile(r"(?<![a-z_])loss:\s*([\d.eE+-]+)")
EVAL = re.compile(r"eval[_ ]loss[:=]\s*([\d.eE+-]+)", re.IGNORECASE)
SCALE = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}


def parse(path):
    """LeRobot prints big steps rounded ("step:1K" for 1050..1949). Train lines come every log_freq steps, so a
    rounded step that does not move forward is taken as the previous step + log_freq."""
    train, evals, last_step, interval = [], [], 0, 0
    for line in open(path, errors="ignore"):
        step = STEP.search(line)
        if step:
            value = int(float(step.group(1)) * SCALE[step.group(2)])
            if step.group(2) and interval and abs(value - last_step - interval) <= SCALE[step.group(2)] / 2:
                value = last_step + interval
            elif not step.group(2) and value > last_step and train and not interval:
                interval = value - last_step
            last_step = value
        ev = EVAL.search(line)
        if ev:
            evals.append((last_step, float(ev.group(1))))
        elif step and LOSS.search(line):
            train.append((last_step, float(LOSS.search(line).group(1))))
    return train, evals


def main():
    log, out = sys.argv[1], sys.argv[2]
    train, evals = parse(log)
    print(f"{len(train)} train points, {len(evals)} eval points")
    if not train:
        return
    csv_path = out.rsplit(".", 1)[0] + ".csv"
    with open(csv_path, "w") as f:
        f.write("step,kind,loss\n")
        f.writelines(f"{s},train,{v}\n" for s, v in train)
        f.writelines(f"{s},validation,{v}\n" for s, v in evals)
    print(f"Saved {csv_path}")
    try:
        import matplotlib
    except ImportError:
        print("matplotlib not installed: CSV only (pip install matplotlib for the PNG)")
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*train), label="train loss")
    if evals:
        ax.plot(*zip(*evals), "o-", label="validation loss")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
