"""Preflight the intervention against actual HF reward-head pooling on a loaded RM."""
import numpy as np
import torch
from .core import Intervention, make_layout


def audit(model, tokenizer, rows, args):
    layout=make_layout(model)
    entry=next(e for e in reversed(layout) if e['name'].endswith('down_proj'))
    selected=np.arange(entry['offset'],entry['offset']+entry['width'])
    medians=np.zeros(sum(e['width'] for e in layout),dtype=np.float32)
    medians[selected]=np.linspace(-1,1,entry['width'])
    results=[]
    for row in rows[:3]:
        text=tokenizer.apply_chat_template([{'role':'user','content':row['prompt']},
             {'role':'assistant','content':row['chosen'][0] if isinstance(row['chosen'],list) else row['chosen']}],
             tokenize=False,add_generation_prompt=False)
        enc=tokenizer(text,return_tensors='pt',add_special_tokens=args.add_special_tokens,
                      truncation=True,max_length=args.max_length).to(args.device)
        with torch.inference_mode():
            out=model(**enc,use_cache=False,output_hidden_states=True)
            reward_pos=int(torch.arange(enc['input_ids'].shape[1],device=args.device).masked_fill(
                enc['input_ids'][0].eq(model.config.pad_token_id),-1).max())
            native=float(out.logits.float().item())
            direct=float(model.score(out.hidden_states[-1])[:,reward_pos].float().item())
            if abs(native-direct)>1e-5:raise ValueError('Reward pooling audit does not reproduce native logit')
            rec={'reward_position':reward_pos,'attention_position':int(enc['attention_mask'][0].nonzero()[-1]),'base':native}
            for mode in ('attention_last','reward_pool'):
                with Intervention(model,layout,selected,medians,token_position=mode) as hook:
                    hook.set_inputs(enc['input_ids'],enc['attention_mask'])
                    rec[mode]=float(model(**enc,use_cache=False).logits.float().item())
            results.append(rec)
    mismatched=[r for r in results if r['reward_position']!=r['attention_position']]
    if not mismatched:raise ValueError('Expected HelpSteer3 EOS/padding mismatch was not reproduced')
    if any(r['attention_last']!=r['base'] for r in mismatched):raise ValueError('Legacy downstream-token intervention unexpectedly changed reward')
    if not all(abs(r['reward_pool']-r['base'])>1e-5 for r in mismatched):raise ValueError('Corrected intervention failed to affect reward')
    return {'passed':True,'probe':'replace final down_proj output channels at chosen token; audit only, not fitted CIRM','rows':results}
