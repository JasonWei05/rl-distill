"""FLOP accounting of the run board (rl-distill-scripts/analysis/run_board/build.py): a hand-computed example, and its
relation to analysis/qwen3_flops_matched_opd_vs_rl.py (equal when every response in a step has the same lengths)."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rl-distill-scripts"))

from analysis import qwen3_flops_matched_opd_vs_rl as ref  # noqa: E402
from analysis.run_board import build as B  # noqa: E402

# Qwen3-1.7B-Base: hidden 2048, 28 layers, intermediate 6144, 16 query heads, 8 key-value heads, head dim 128
#   blocks  Nb = 28 * (2*2048*16*128 + 2*2048*8*128 + 3*2048*6144) = 28 * 50,331,648
#   N = Nb + 2048 * 151,936 (LM head), A = 28 * 16 * 128
NB_17, N_17, A_17 = 1_409_286_144, 1_720_451_072, 57_344
# Qwen3-4B-Base: hidden 2560, 36 layers, intermediate 9728, 32 query heads, 8 key-value heads, head dim 128
NB_4, N_4, A_4 = 3_633_315_840, 4_022_272_000, 147_456
# Qwen3-8B-Base: hidden 4096, 36 layers, intermediate 12288, 32 query heads, 8 key-value heads, head dim 128
#   blocks  Nb = 36 * (2*4096*32*128 + 2*4096*8*128 + 3*4096*12288) = 36 * 192,937,984
#   N = Nb + 4096 * 151,936 (LM head), A = 36 * 32 * 128
NB_8, N_8, A_8 = 6_945_767_424, 7_568_097_280, 147_456

# One forward over a 100-token prompt and a 400-token response:
#   1.7B: 2*Nb*100 + 2*N*400 + 2*A*500^2 = 281,857,228,800 + 1,376,360,857,600 + 28,672,000,000
#   4B:   726,663,168,000 + 3,217,817,600,000 + 73,728,000,000
FWD_17, FWD_4 = 1_686_890_086_400, 4_018_208_768_000


def row(prompt, response, groups, responses, mixed):
    return {
        "prompt_length/mean": prompt,
        "response_length/mean": response,
        "train/reward_group/total/count": groups,
        "train/num_responses_all_generated": responses,
        "train/reward_group/mixed/count": mixed,
    }


def test_model_constants():
    assert B.consts("1p7b") == {"N": N_17, "Nb": NB_17, "A": A_17}
    assert B.consts("4b") == {"N": N_4, "Nb": NB_4, "A": A_4}
    assert B.consts("8b") == {"N": N_8, "Nb": NB_8, "A": A_8}
    assert ref.fwd(B.consts("1p7b"), 100, 400) == FWD_17
    assert ref.fwd(B.consts("4b"), 100, 400) == FWD_4


def test_rl_step_by_hand():
    # 4 groups of 16 (64 responses), prompt 100, response 400, 3 groups with mixed rewards.
    #   prefill, once per group:  4 * (2*Nb*100 + 2*A*100^2)               = 4 * 283,004,108,800
    #   decode, per response:    64 * (2*N*400 + 2*A*(500^2 - 100^2))      = 64 * 1,403,885,977,600
    #   training, mixed groups:  16 * 3 responses * 3 forwards * FWD_17    = 144 * 1,686,890,086,400
    generation = 4 * 283_004_108_800 + 64 * 1_403_885_977_600
    assert generation == 90_980_719_001_600
    step = generation + 144 * FWD_17
    assert step == 333_892_891_443_200
    assert B.cum_flops("1p7b", {1: row(100.0, 400.0, 4.0, 64.0, 3.0)}, 1, g=16) == {1: step}
    # a group of all-correct or all-wrong responses is generated but not trained on
    assert B.cum_flops("1p7b", {1: row(100.0, 400.0, 4.0, 64.0, 0.0)}, 1, g=16) == {1: generation}


def test_rl_cumulative_uses_nearest_logged_step():
    first = 333_892_891_443_200
    # second row: response 200, 1 mixed group
    #   4 * 283,004,108,800 + 64 * (2*N*200 + 2*A*(300^2 - 100^2)) + 48 * (2*Nb*100 + 2*N*200 + 2*A*300^2)
    second = 4 * 283_004_108_800 + 64 * 697_355_468_800 + 48 * 980_359_577_600
    assert second == 92_820_026_163_200
    rows = {1: row(100.0, 400.0, 4.0, 64.0, 3.0), 3: row(100.0, 200.0, 4.0, 64.0, 1.0)}
    # step 2 has no metrics row: the nearest logged step is used (the earlier one on a tie), step 4 uses step 3
    expected = {1: first, 2: 2 * first, 3: 2 * first + second, 4: 2 * first + 2 * second}
    assert B.cum_flops("1p7b", rows, 4, g=16) == expected
    assert B.cum_flops("1p7b", {}, 4) == {}


def test_opd_step_by_hand():
    # per response: student generation + student training (3 forwards) + one teacher forward
    per_response = 4 * FWD_17 + FWD_4
    assert per_response == 10_765_769_113_600
    rows = {1: row(100.0, 400.0, 2.0, 32.0, 0.0)}
    assert B.opd_cum_flops("1p7b", "4b", rows, 2) == {1: 32 * per_response, 2: 64 * per_response}


def reference_inputs(prompt, response, correct, all_one, all_zero):
    """History row and trace table of the reference script for a 64 x 16 step with the given per-sample lengths."""
    total = ref.RL_GROUPS * ref.RL_N
    hist = {
        1: {
            "prompt_length/mean": float(np.mean(prompt)),
            "response_length/mean": float(np.mean(response)),
            "train/num_responses_all_generated": total,
            "train/reward_group/all_one/count": all_one,
            "train/reward_group/all_zero/count": all_zero,
            "train/acc_mean": (200 + ref.RL_N * all_one) / total,  # 200 correct responses inside the mixed groups
        }
    }
    return hist, {1: (np.asarray(prompt, float), np.asarray(response, float), np.asarray(correct, bool))}


def test_matches_reference_script_at_equal_lengths():
    student, teacher = B.consts("1p7b"), B.consts("4b")
    hist, tables = reference_inputs([100.0] * 4, [400.0] * 4, [True, False, True, False], all_one=10, all_zero=20)
    rl = ref.rl_step(student, hist, tables, 1)
    mine = B.cum_flops("1p7b", {1: row(100.0, 400.0, 64.0, 1024.0, 34.0)}, 1, g=16)[1]
    assert mine == pytest.approx(rl["gen"] + rl["train"], rel=1e-12)

    opd = ref.opd_step(student, teacher, hist, tables, 1)
    mine = B.opd_cum_flops("1p7b", "4b", {1: row(100.0, 400.0, 0.0, float(ref.OPD_BATCH), 0.0)}, 1)[1]
    assert mine == pytest.approx(opd["gen"] + opd["teacher"] + opd["train"], rel=1e-12)


def test_mean_length_approximation_drops_the_length_variance():
    # responses of 200 and 600 tokens (mean 400): the board evaluates attention at the mean length, the reference script
    # per sample, so the reference is larger by 2*A*var(prompt + response) per forward, var = 200^2
    student, teacher = B.consts("1p7b"), B.consts("4b")
    hist, tables = reference_inputs([100.0, 100.0], [200.0, 600.0], [True, False], all_one=10, all_zero=20)
    opd = ref.opd_step(student, teacher, hist, tables, 1)
    mine = B.opd_cum_flops("1p7b", "4b", {1: row(100.0, 400.0, 0.0, float(ref.OPD_BATCH), 0.0)}, 1)[1]
    gap = ref.OPD_BATCH * (4 * 2 * A_17 + 2 * A_4) * 200.0**2
    assert opd["gen"] + opd["teacher"] + opd["train"] - mine == pytest.approx(gap, rel=1e-9)
