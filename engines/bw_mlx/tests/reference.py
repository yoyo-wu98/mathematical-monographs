"""Run only with the separate local Transformers venv, offline and CPU-only."""
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)
job = json.load(sys.stdin)
report = {}
for path in job['tokenizers']:
    t = AutoTokenizer.from_pretrained(path, local_files_only=True)
    report[path] = [t.encode(s, add_special_tokens=False) for s in job['prompts']]
print(json.dumps(report))
if 'model' in job:
    model = AutoModelForCausalLM.from_pretrained(job['model'], local_files_only=True,
                                                 dtype=torch.bfloat16, attn_implementation='eager').eval()
    ids = torch.tensor([job['ids']])
    with torch.inference_mode():
        for tag in ['bf16','fp32']:
            if tag == 'fp32':
                model.float()
            out = model(ids, use_cache=False, output_hidden_states=True)
            data = {str(i): a.float().numpy() for i, a in enumerate(out.hidden_states)}
            import numpy as np
            np.savez(Path(job['work'])/(tag+'.npz'), logits=out.logits.float().numpy(), **data)
