"""Gemma 4 base few-shot prompt comparison: sample N responses per Gemma-band validation question (easy/medium/hard, 300 q each)
under a given chat template, with the RL rollout's stops (literal <end_of_turn>/<start_of_turn>) and temp 1.0 / top_p 1.0.
Writes JSONL (one row per question with all responses); grade with fewshot_prompt_compare_grade.py (separate process:
math_verify's spawn pool does not work inside the vLLM process)."""
import argparse, json, os
import pandas as pd
from vllm import LLM, SamplingParams

p = argparse.ArgumentParser()
p.add_argument('--model', required=True); p.add_argument('--template', required=True); p.add_argument('--data_dir', required=True)
p.add_argument('--out', required=True); p.add_argument('--n', type=int, default=8); p.add_argument('--max_tokens', type=int, default=8192)
p.add_argument('--gpu_mem', type=float, default=0.85)
a = p.parse_args()
tpl = open(a.template).read()
llm = LLM(model=a.model, max_model_len=12288, gpu_memory_utilization=a.gpu_mem, limit_mm_per_prompt={'image': 0, 'audio': 0},
          enable_prefix_caching=True, seed=0)
tok = llm.get_tokenizer()
rows, prompts = [], []
for band in ['easy', 'medium', 'hard']:
    d = pd.read_parquet(os.path.join(a.data_dir, f'deepscaler_gemma4_26b_{band}_val300_x16.parquet'))
    for _, r in d.iterrows():
        text = tok.apply_chat_template(list(r.prompt), chat_template=tpl, add_generation_prompt=True, tokenize=False)
        ids = tok.encode(text, add_special_tokens=False)  # template emits bos itself
        prompts.append({'prompt_token_ids': list(ids)})
        rows.append({'band': band, 'uid': r.uid, 'answer': r.reward_model['ground_truth'], 'prompt_tokens': len(ids)})
print('PROMPT_TOKENS', min(x['prompt_tokens'] for x in rows), max(x['prompt_tokens'] for x in rows), flush=True)
print('PROMPT_EXAMPLE_TAIL', repr(tok.decode(prompts[0]['prompt_token_ids'][-60:])), flush=True)
sp = SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, stop=['<end_of_turn>', '<start_of_turn>'], seed=0)
outs = llm.generate(prompts, sp)
with open(a.out, 'w') as f:
    for r, o in zip(rows, outs):
        r['responses'] = [c.text for c in o.outputs]; r['tokens'] = [len(c.token_ids) for c in o.outputs]
        r['finish'] = [c.finish_reason for c in o.outputs]
        f.write(json.dumps(r) + '\n')
print('GEN_DONE', a.out, flush=True)
