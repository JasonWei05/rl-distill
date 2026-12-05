#!/usr/bin/env python3
"""FLOPs-matched 1.7B medium: direct 1.7B-base RL vs (4B RL to step k) + OPD 4B@k -> 1.7B-base.

Essential-FLOP accounting (no checkpoint recompute, padding, old-logprob recompute, validation, prompt-position LM head):
  linear: 2*N_mm per response token, 2*N_blk per prompt token, per forward (training = 3x forward)
  attention scores (QK^T + AV): 2*A*S^2 per causal forward over S tokens, A = layers*q_heads*head_dim
  RL step: generation for all 1024 samples (prompt prefill once per group) + training ONLY on samples from
           groups with mixed correctness (all-correct / all-wrong groups have zero GRPO advantage)
  OPD step: student generation + teacher scoring + student training, all 128 samples
Per-sample lengths come from the per-step train/generations W&B tables (100 random traces, retokenized), rescaled
so their prompt/response means match the exact logged batch means. Correctness per trace is recovered from its score
minus the DAPO overlong penalty.

  python rl-distill-scripts/analysis/qwen3_flops_matched_opd_vs_rl.py DIR --download [--tags opd_s200]  # fetch tables + history
  python rl-distill-scripts/analysis/qwen3_flops_matched_opd_vs_rl.py DIR              # ledger + plot
  python rl-distill-scripts/analysis/qwen3_flops_matched_opd_vs_rl.py --from-json FILE # replot saved ledger
"""
import argparse, glob, json, os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

RUNS = {
    "rl1p7b": "q3-1.7b-medium-es5-s42-v1",
    "rl4b": "q3-4b-medium-es5-s42-v1",
    **{f"opd_s{k}": f"q3-opd-q4bm-s{k}-to-q1p7b-base-pgk1-base-v1-s42" for k in (20, 50, 100, 150, 200, 250, 510)},
}
SCALARS = ["response_length/mean", "prompt_length/mean", "train/acc_mean", "train/reward_group/all_zero/count",
           "train/reward_group/all_one/count", "train/reward_group/mixed/count", "train/num_responses_all_generated"]
VAL = "val-core/math/acc/mean@16"
OPD_STEPS = 200
RL_N, RL_GROUPS, OPD_BATCH = 16, 64, 128
OVERLONG_START, OVERLONG_LEN = 8192 - 2048, 2048


def download(root, tags):
    import wandb

    api = wandb.Api(timeout=180)
    for tag in tags or RUNS:
        rid = RUNS[tag]
        run = api.run(f"rl-distill/DAPO/{rid}")
        d = os.path.join(root, tag)
        os.makedirs(d, exist_ok=True)
        # one sampled-history query per metric (samples > steps -> every logged row), merged by step: scan_history() drops the
        # steps logged after a resume on resumed runs
        by_step = {}
        for key in [*SCALARS, VAL]:
            h = run.history(keys=[key], samples=100000, pandas=True)
            for step, value in zip(h["_step"], h[key]):
                by_step.setdefault(int(step), {"_step": int(step)})[key] = float(value)
        hist = [{k: row.get(k) for k in ["_step", *SCALARS, VAL]} for _, row in sorted(by_step.items())]
        json.dump(hist, open(os.path.join(d, "history.json"), "w"))
        files = [f for f in run.files(per_page=1000) if f.name.startswith("media/table/train/generations_")]
        with ThreadPoolExecutor(16) as ex:
            list(ex.map(lambda f: f.download(root=d, replace=False, exist_ok=True), files))
        print(tag, rid, len(hist), "history rows,", len(files), "tables")


def model_consts(name):
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(name)
    h, L, I, nq, nkv, dh = c.hidden_size, c.num_hidden_layers, c.intermediate_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim
    n_blk = L * (2 * h * nq * dh + 2 * h * nkv * dh + 3 * h * I)
    return dict(N=n_blk + h * c.vocab_size, Nb=n_blk, A=L * nq * dh)


def load_run(root, tag, tok):
    """Per-step dict: logged scalars + retokenized (p, r, correct) arrays from that step's trace table."""
    hist = {row["_step"]: row for row in json.load(open(os.path.join(root, tag, "history.json")))}
    tables = {}
    for f in glob.glob(os.path.join(root, tag, "media/table/train/generations_*.table.json")):
        t = json.load(open(f))
        step = t["data"][0][0]
        p = np.array([len(x) for x in tok([row[1] for row in t["data"]], add_special_tokens=False)["input_ids"]], float)
        r = np.array([len(x) for x in tok([row[2] for row in t["data"]], add_special_tokens=False)["input_ids"]], float)
        score = np.array([row[3] for row in t["data"]], float)
        penalty = -np.clip((r - OVERLONG_START) / OVERLONG_LEN, 0, 1) if tag.startswith("rl") else 0.0
        tables[step] = (p, r, score - penalty > 0.5)
    return hist, tables


def per_sample_lengths(hist, tables, step):
    """Table lengths for `step` (nearest logged table if missing) rescaled to the exact batch means."""
    nearest = min(tables, key=lambda s: abs(s - step))
    p, r, correct = tables[nearest]
    row = hist[step]
    return p * row["prompt_length/mean"] / p.mean(), r * row["response_length/mean"] / r.mean(), correct


def fwd(m, p, r):
    """Per-sample forward FLOPs over prompt p + response r (full causal sequence)."""
    return 2 * m["Nb"] * p + 2 * m["N"] * r + 2 * m["A"] * (p + r) ** 2


def rl_step(m, hist, tables, step):
    p, r, correct = per_sample_lengths(hist, tables, step)
    row = hist[step]
    total = row["train/num_responses_all_generated"]
    n_all_one, n_all_zero = RL_N * row["train/reward_group/all_one/count"], RL_N * row["train/reward_group/all_zero/count"]
    mixed_correct = row["train/acc_mean"] * total - n_all_one
    mixed_wrong = total - n_all_one - n_all_zero - mixed_correct

    def trained(x):  # summed over mixed-group samples, using the per-correctness-class mean of x
        cls = lambda mask: x[mask].mean() if mask.any() else x.mean()
        return mixed_correct * cls(correct) + mixed_wrong * cls(~correct)

    prefill_attn, decode_attn = 2 * m["A"] * p**2, 2 * m["A"] * ((p + r) ** 2 - p**2)
    gen_attn = RL_GROUPS * prefill_attn.mean() + total * decode_attn.mean()
    gen = RL_GROUPS * np.mean(2 * m["Nb"] * p) + total * np.mean(2 * m["N"] * r) + gen_attn
    train_attn = 6 * m["A"] * (p + r) ** 2
    train = 3 * fwd(m, p, r)
    return dict(gen=gen, train=trained(train), train_all=total * train.mean(), attn=gen_attn + trained(train_attn),
                frac_trained=(mixed_correct + mixed_wrong) / total)


def opd_step(s, t, hist, tables, step):
    p, r, _ = per_sample_lengths(hist, tables, step)
    gen, teacher, train = fwd(s, p, r).mean(), fwd(t, p, r).mean(), 3 * fwd(s, p, r).mean()
    attn = np.mean(2 * s["A"] * (p + r) ** 2 * 4 + 2 * t["A"] * (p + r) ** 2)
    return dict(gen=OPD_BATCH * gen, teacher=OPD_BATCH * teacher, train=OPD_BATCH * train, attn=OPD_BATCH * attn)


def cumulative(steps_flops):
    steps = sorted(steps_flops)
    return dict(zip(steps, np.cumsum([steps_flops[s] for s in steps])))


def opd_point(k, hist, tables, student, teacher_model, teacher_flops, peak_step_limit):
    steps = sorted(st for st, v in hist.items() if st >= 1 and v.get("response_length/mean") is not None)
    led = {st: opd_step(student, teacher_model, hist, tables, st) for st in steps}
    cum = {0: 0.0, **cumulative({st: v["gen"] + v["teacher"] + v["train"] for st, v in led.items()})}
    vals = sorted((st, v[VAL]) for st, v in hist.items() if st in cum and v.get(VAL) is not None)
    best_step, best = max(((st, y) for st, y in vals if 1 <= st <= peak_step_limit), key=lambda x: x[1])
    point = dict(k=k, x=teacher_flops + cum[best_step], teacher=teacher_flops, opd=cum[best_step], y=best,
                 best_step=best_step, last_step=steps[-1], peak_step_limit=peak_step_limit,
                 attn_share=sum(v["attn"] for v in led.values()) / cum[steps[-1]],
                 curve=[(teacher_flops + cum[st], y) for st, y in vals])
    if OPD_STEPS in hist and hist[OPD_STEPS].get(VAL) is not None:
        point["at_200"] = dict(step=OPD_STEPS, x=teacher_flops + cum[OPD_STEPS], y=hist[OPD_STEPS][VAL])
    return point


def main(root, out_png):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    s, t = model_consts("Qwen/Qwen3-1.7B-Base"), model_consts("Qwen/Qwen3-4B-Base")
    runs = {tag: load_run(root, tag, tok) for tag in RUNS}

    ledgers = {}
    for tag, m in (("rl1p7b", s), ("rl4b", t)):
        hist, tables = runs[tag]
        steps = sorted(k for k, v in hist.items() if k >= 1 and v.get("response_length/mean") is not None)
        led = {k: rl_step(m, hist, tables, k) for k in steps}
        ledgers[tag] = led
        tot = {key: sum(v[key] for v in led.values()) for key in ("gen", "train", "train_all", "attn")}
        print(f"{tag}: steps 1-{steps[-1]}  total {(tot['gen'] + tot['train']) / 1e18:.1f} EFLOP "
              f"(gen {tot['gen'] / 1e18:.1f}, train {tot['train'] / 1e18:.1f}; without zero-adv exclusion "
              f"{(tot['gen'] + tot['train_all']) / 1e18:.1f}); attention share {tot['attn'] / (tot['gen'] + tot['train']):.1%}; "
              f"mean fraction of samples trained {np.mean([v['frac_trained'] for v in led.values()]):.1%}")
    rl_cum = {tag: cumulative({k: v["gen"] + v["train"] for k, v in led.items()}) for tag, led in ledgers.items()}

    hist, _ = runs["rl1p7b"]
    rl_val = sorted((k, v[VAL]) for k, v in hist.items() if v.get(VAL) is not None and k >= 1)
    rl_curve = [(rl_cum["rl1p7b"][k], max(y for kk, y in rl_val if kk <= k), y) for k, y in rl_val]
    hist, _ = runs["rl4b"]
    teacher_curve = sorted((rl_cum["rl4b"][k], v[VAL], k) for k, v in hist.items() if v.get(VAL) is not None and k >= 1)

    points = []
    for k in (20, 50, 100, 150, 200, 250, 510):
        hist, tables = runs[f"opd_s{k}"]
        teacher = rl_cum["rl4b"][k]
        limit = max(hist) if k == 510 else OPD_STEPS
        pt = opd_point(k, hist, tables, s, t, teacher, limit)
        points.append(pt)
        print(f"4B@{k:>3} -> OPD: teacher {teacher / 1e18:6.2f} + OPD {pt['opd'] / 1e18:.2f} = "
              f"{pt['x'] / 1e18:.2f} EFLOP; best val (steps 1-{limit}) {100 * pt['y']:.2f} "
              f"@ OPD step {pt['best_step']}; curve logged to step {pt['last_step']}")

    best_rl = max(rl_val, key=lambda x: x[1])
    print(f"1.7B RL best val {100 * best_rl[1]:.1f} @ step {best_rl[0]} = {rl_cum['rl1p7b'][best_rl[0]] / 1e18:.1f} EFLOP")
    json.dump(dict(rl_curve=rl_curve, teacher_curve=teacher_curve, points=points, rl_last_step=rl_val[-1][0]),
              open(os.path.splitext(out_png)[0] + ".json", "w"), indent=1)
    plot(rl_curve, teacher_curve, points, out_png, rl_last_step=rl_val[-1][0])


def plot(rl_curve, teacher_curve, points, out_png, rl_last_step):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = [pt for pt in points if pt["k"] != 510]
    anchor = next((pt for pt in points if pt["k"] == 510), None)
    if anchor:
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 6.5), gridspec_kw={"width_ratios": [3.2, 1.3]})
        ax, right = axes
    else:
        fig, ax = plt.subplots(figsize=(11, 6.5))
        axes = [ax]
    x, best, raw = (np.array(c) for c in zip(*rl_curve))
    ax.plot(x / 1e18, 100 * raw, color="tab:blue", alpha=0.25, lw=1)
    ax.plot(x / 1e18, 100 * best, color="tab:blue", lw=2, label="1.7B direct RL: running best")
    x_max = 1.05 * max(max(c[0] for c in pt["curve"]) for pt in sweep)
    tx, ty, tk = (np.array(c) for c in zip(*teacher_curve))
    shown = tx <= x_max
    ax.plot(tx[shown] / 1e18, 100 * ty[shown], color="tab:red", alpha=0.35, lw=1.2, ls="--", label="4B RL teacher")
    for pt in sweep:
        i = int(np.argmin(np.abs(tk - pt["k"])))
        ax.scatter(tx[i] / 1e18, 100 * ty[i], s=25, zorder=3, facecolor="white", edgecolor="tab:red", alpha=0.7)
    for pt in sweep:
        cx, cy = (np.array(c) for c in zip(*pt["curve"]))
        ax.plot(cx / 1e18, 100 * cy, color="tab:red", alpha=0.25, lw=1)
        ax.scatter(pt["x"] / 1e18, 100 * pt["y"], s=60, zorder=3, color="tab:red")
        ax.annotate(f"4B@{pt['k']}", (pt["x"] / 1e18, 100 * pt["y"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.plot([], [], color="tab:red", alpha=0.25, lw=1, label="1.7B OPD: validation curve")
    ax.scatter([], [], color="tab:red", s=60, label=f"Sweep: OPD peak within {OPD_STEPS} steps")
    if x_max > x[-1]:  # the RL run has stopped: its best is final, so carry it to the right edge
        ax.plot([x[-1] / 1e18, x_max / 1e18], [100 * best[-1]] * 2, color="tab:blue", lw=1.5, ls="--",
                label=f"Direct RL final best: {100 * best[-1]:.2f}% (stopped at {rl_last_step})")
    ax.set_xlim(-0.6, x_max / 1e18)
    if anchor:
        right_min = anchor["teacher"] / 1e18 - 0.6
        right_max = max(c[0] for c in anchor["curve"]) / 1e18 + 0.6
        right.set_xlim(right_min, right_max)
        shown = (tx / 1e18 >= right_min) & (tk <= anchor["k"])
        right.plot(tx[shown] / 1e18, 100 * ty[shown], color="tab:red", alpha=0.35, lw=1.2, ls="--")
        i = int(np.argmin(np.abs(tk - anchor["k"])))
        right.scatter(tx[i] / 1e18, 100 * ty[i], s=40, facecolor="white", edgecolor="tab:red", zorder=3)
        right.annotate(f"Best 4B teacher: {100 * ty[i]:.2f}%\nRL step {anchor['k']}",
                       (tx[i] / 1e18, 100 * ty[i]), xytext=(8, -5), textcoords="offset points", va="top", fontsize=9)
        cx, cy = (np.array(c) for c in zip(*anchor["curve"]))
        right.plot(cx / 1e18, 100 * cy, color="tab:red", alpha=0.3, lw=1)
        right.scatter(anchor["x"] / 1e18, 100 * anchor["y"], marker="*", s=180, color="tab:red", zorder=4,
                      label="Best-teacher OPD: peak over full run")
        right.annotate(f"Best OPD: {100 * anchor['y']:.2f}%\nStep {anchor['best_step']} (extended run)",
                       (anchor["x"] / 1e18, 100 * anchor["y"]), xytext=(0, 25), textcoords="offset points",
                       ha="center", fontsize=9, arrowprops=dict(arrowstyle="-", color="tab:red", lw=0.8))
        at_200 = anchor.get("at_200")
        if at_200:
            right.scatter(at_200["x"] / 1e18, 100 * at_200["y"], s=55, marker="D", color="tab:red", zorder=4)
            right.annotate(f"OPD step 200: {100 * at_200['y']:.2f}%",
                           (at_200["x"] / 1e18, 100 * at_200["y"]), xytext=(0, -55), textcoords="offset points",
                           ha="center", fontsize=9, arrowprops=dict(arrowstyle="-", color="tab:red", lw=0.8))
        right.axhline(100 * best[-1], color="tab:blue", lw=1.5, ls="--")
        right.text(0.98, 100 * best[-1] - 3, f"Direct RL: {100 * best[-1]:.2f}%",
                   transform=right.get_yaxis_transform(), ha="right", va="top", color="tab:blue", fontsize=9)
        ax.spines["right"].set_visible(False)
        right.spines["left"].set_visible(False)
        right.tick_params(axis="y", left=False, labelleft=False)
        # Identical diagonal marks on both panels make the omitted compute range explicit.
        for panel, edge in ((ax, 1), (right, 0)):
            panel.plot([edge, edge], [0, 1], transform=panel.transAxes, linestyle="none",
                       marker=[(-1, -0.6), (1, 0.6)], markersize=10, color="black", clip_on=False)
    ax.set_ylabel("Validation accuracy (mean@16, %)")
    for panel in axes:
        panel.grid(alpha=0.3)
    fig.suptitle("4B RL → 1.7B On-Policy Distillation\nvs. 1.7B Direct RL\nDeepScaleR — Medium Difficulty", fontsize=14)
    fig.supxlabel("Total training compute (EFLOP; includes teacher RL + OPD)", y=0.19, fontsize=11)
    handles, labels = [], []
    for panel in axes:
        h, labels_here = panel.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(labels_here)
    fig.legend(handles, labels, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=2, frameon=False)
    fig.text(0.5, 0.01, "1 EFLOP = 10¹⁸ FLOPs. Essential compute includes attention; zero-advantage RL groups incur generation only.",
             ha="center", fontsize=8, color="0.35")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.81, wspace=0.07)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print("wrote", out_png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?")
    ap.add_argument("--from-json", help="render an existing ledger without fetching or retokenizing traces")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--tags", nargs="*", help="with --download: only these RUNS keys")
    ap.add_argument("--out", default="rl-distill-scripts/figures/qwen3_flops_matched_opd_vs_rl_medium.png")
    a = ap.parse_args()
    if a.from_json:
        with open(a.from_json) as f:
            data = json.load(f)
        plot(data["rl_curve"], data["teacher_curve"], data["points"], a.out, rl_last_step=data["rl_last_step"])
    elif a.root:
        download(a.root, a.tags) if a.download else main(a.root, a.out)
    else:
        ap.error("root is required unless --from-json is provided")
