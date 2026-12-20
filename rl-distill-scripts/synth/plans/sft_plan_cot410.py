"""plans/sft_plan_cot410.py <out dir> <pretrain run>...: per pretrained model, one plan (pod) with SFT on the new 410m traces
(data chess_cot410_inj and chess_cot410_noinj) at the run's pretraining lr (configs: batch 64, 1875 steps, pretraining
schedule), bf16 compute, plus eval_curve.py (B1-B5, n 16, every 250th step and the last) next to each SFT, each on its own GPU.
VARIANTS=noinj (env) plans only the not-injected SFT (the 20m / 32m models). TRACES (env, default cot410) names another
trace set: data chess_<TRACES>_<variant>, plans <TRACES>-<size>-<tokens>.json (cot410tpp: the traces of the chess_tpp100 410m).
EVERY (env, default 250): the evaluation curve's step spacing (1000 for the 5,000-step SFT of the cot320 sets)."""
import json, os, re, sys
CHUNK = {"5m": 16, "10m": 16, "20m": 16, "32m": 16, "50m": 16, "100m": 8, "200m": 8, "410m": 4}
VARIANTS = os.environ.get("VARIANTS", "inj noinj").split()
TRACES = os.environ.get("TRACES", "cot410")
EVERY = os.environ.get("EVERY", "250")
if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1].startswith("-"):  # no run, or --help
        sys.exit(__doc__)
    plans = [f"{TRACES}-{run.split('_')[0]}-{run.split('_')[1]}.json" for run in sys.argv[2:]]
    if len(set(plans)) < len(plans):  # a plan is named by its size and tokens: the second would replace the first
        sys.exit(f"two of the runs share a size and a token budget ({max(plans, key=plans.count)}): give them separate out dirs")
    for run in sys.argv[2:]:
        size, lr = run.split("_")[0], float(re.search(r"_lr([\d.e-]+)_s", run).group(1))
        name, init = f"{run}_sftlr{lr:g}", f"chess/bases_pt/{run}"
        sfts, evals = [], []
        for v in VARIANTS:
            d = f"chess_{TRACES}_{v}"
            sft = f"runs/{d}/sft/{name}"
            sfts.append({"run": sft, "done": "DONE", "inputs": [init], "share": 1.0, "gpus": 1, "cmds": [
                ["sft.py", "--data", f"data/{d}", "--size", name, "--seed", "0", "--init", init, "--out", sft, "--chunk", str(CHUNK[size]),
                 "--lr", f"{lr:g}", "--dtype", "bfloat16", "--wandb-project", f"synth-{d}-sft", "--wandb-id", f"{d}-sft-{name}"]]})
            evals.append({"run": f"runs/{d}/sft_eval/{name}", "done": "DONE", "inputs": [sft], "share": 1.0, "gpus": 1, "cmds": [
                ["eval_curve.py", "--run", sft, "--data", f"data/{d}", "--n", "16", "--every", EVERY, "--out", f"runs/{d}/sft_eval/{name}"]]})
        json.dump({"data": [f"chess_{TRACES}_{v}" for v in VARIANTS], "jobs": sfts + evals},
                  open(f"{sys.argv[1]}/{TRACES}-{size}-{run.split('_')[1]}.json", "w"), indent=1)
        print(run, "->", [j["run"] for j in sfts + evals])
