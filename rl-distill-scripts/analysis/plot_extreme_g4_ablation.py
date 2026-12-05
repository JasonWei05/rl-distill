"""Val mean@16 (+ entropy) curves for the small-batch extreme group-4 runs: seed-42 originals vs seed 43 vs LR 5e-7.

Parses the per-attempt pod logs kept by the supervisors; later attempts override earlier ones per step.
"""
import glob, re, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

SUP = "/mnt/efs/jasonwei/rl-distill/.scale_train_supervisors"
R4, ABL = f"{SUP}/qwen3-v2-tis-r4-20261120/runs", f"{SUP}/qwen3-v2-tis-r4-g4abl-20261121/runs"
PANELS = {
    "Qwen3-4B · extreme · mb16 · group 4": [
        ("seed 42, LR 1e-6", f"{R4}/q3-4b-v2tis-extreme-mb16-g4-s42"),
        ("seed 43, LR 1e-6", f"{ABL}/q3-4b-v2tis-extreme-mb16-g4-s43"),
        ("seed 42, LR 5e-7", f"{ABL}/q3-4b-v2tis-extreme-mb16-g4-lr5e7-s42")],
    "Qwen3-1.7B · extreme · mb32 · group 4": [
        ("seed 42, LR 1e-6", f"{R4}/q3-1p7b-v2tis-extreme-mb32-g4-s42"),
        ("seed 43, LR 1e-6", f"{ABL}/q3-1p7b-v2tis-extreme-mb32-g4-s43"),
        ("seed 42, LR 5e-7", f"{ABL}/q3-1p7b-v2tis-extreme-mb32-g4-lr5e7-s42")],
}
STEP = re.compile(r"step:(\d+) - ")
VAL = re.compile(r"val-core/math/acc/mean@16:(?:np\.float64\()?([\d.]+)")
INIT = re.compile(r"'val-core/math/acc/mean@16': (?:np\.float64\()?([\d.]+)")
ENT = re.compile(r'rollout_corr/rollout_log_ppl:(?:np\.float64\()?([\d.e+-]+)')  # rollout sampled-token NLL (entropy estimate), as on the run board

def parse(run):
    val, ent = {}, {}
    for f in sorted(glob.glob(f"{run}/pod-logs/*.log")):
        init_seen = False
        for line in open(f, errors="replace"):
            if not init_seen and 0 not in val and (m := INIT.search(line)):
                val[0] = float(m.group(1)); init_seen = True
            if not (s := STEP.search(line)):
                continue
            step = int(s.group(1))
            if m := VAL.search(line): val[step] = float(m.group(1))
            if "rollout_log_ppl" in line and (m := ENT.search(line)): ent[step] = float(m.group(1))
    return dict(sorted(val.items())), dict(sorted(ent.items()))

out = sys.argv[1] if len(sys.argv) > 1 else "extreme_g4_ablation.png"
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex="col")
colors = ["#2a6fdb", "#e0732c", "#3aa676"]
for col, (title, runs) in enumerate(PANELS.items()):
    for (label, run), c in zip(runs, colors):
        val, ent = parse(run)
        if val:
            s, v = zip(*val.items()); v = [100 * x for x in v]
            b = max(range(len(v)), key=v.__getitem__)
            axes[0, col].plot(s, v, "-o", ms=2.5, lw=1.4, color=c, label=f"{label} (best {v[b]:.1f} @ {s[b]})")
            axes[0, col].plot(s[b], v[b], "D", ms=7, color=c, mec="white")
        if ent:
            s, e = zip(*[(k, sum(ent[t] for t in range(k - 9, k + 1) if t in ent) / sum(t in ent for t in range(k - 9, k + 1))) for k in ent])
            axes[1, col].plot(s, e, lw=0.9, color=c, alpha=0.85, label=label)
        print(f"{title} | {label}: {len(val)} val points, last step {max(val) if val else None}")
    axes[0, col].set_title(title); axes[0, col].set_ylabel("val mean@16 (%)"); axes[0, col].legend(fontsize=9)
    axes[1, col].set_ylabel("sampled-token NLL (10-step mean)"); axes[1, col].set_yscale("log"); axes[1, col].set_xlabel("training step"); axes[1, col].legend(fontsize=9)
    for a in axes[:, col]: a.grid(alpha=0.3)
fig.suptitle("Extreme band (0/8), group-4 small-batch runs: seed vs LR")
fig.tight_layout(); fig.savefig(out, dpi=130)
print("wrote", out)
