"""Grade fewshot_prompt_compare_gen.py outputs with the RL grader (verl math_verify.compute_score) and report avg@N / pass@N
per band and mean response length. Usage: python fewshot_prompt_compare_grade.py OUT.jsonl [...]  (writes OUT.graded.jsonl)."""
import json, sys
import os
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault('VERL_MATH_VERIFY_POOL_WORKERS', '24')  # one shared spawn pool; threads only submit/wait
sys.path.insert(0, '/mnt/efs/jasonwei/rl-distill')

from verl.utils.reward_score.math_verify import compute_score


def _grade(args):
    text, gt = args
    return float(compute_score(text, gt))

if __name__ == '__main__':
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        jobs = [(t, r['answer']) for r in rows for t in r['responses']]
        with ThreadPoolExecutor(48) as ex:
            scores = list(ex.map(_grade, jobs))
        i = 0
        for r in rows:
            r['scores'] = scores[i:i + len(r['responses'])]; i += len(r['responses'])
        with open(path.replace('.jsonl', '.graded.jsonl'), 'w') as f:
            for r in rows: f.write(json.dumps(r) + '\n')
        for band in ['easy', 'medium', 'hard']:
            rs = [r for r in rows if r['band'] == band]
            avg = sum(sum(r['scores']) / len(r['scores']) for r in rs) / len(rs)
            pas = sum(max(r['scores']) > 0 for r in rs) / len(rs)
            boxed = sum('\\boxed' in t for r in rs for t in r['responses']) / sum(len(r['responses']) for r in rs)
            ntok = sum(sum(r['tokens']) for r in rs) / sum(len(r['tokens']) for r in rs)
            trunc = sum(f == 'length' for r in rs for f in r['finish']) / sum(len(r['finish']) for r in rs)
            print(f"RESULT {path.split('/')[-1]:40s} {band:6s} avg@8 {100*avg:5.1f} pass@8 {100*pas:5.1f} boxed {100*boxed:5.1f} mean_tok {ntok:6.0f} truncated {100*trunc:4.1f}")
