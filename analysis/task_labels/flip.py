"""Offline counterfactual for Fractal Platonic Tuner.
Run next to decoder.py from the repository root. No generation and no training of Qwen.
"""
import csv, time, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from decoder import decoder, inputs

MODEL="Qwen/Qwen3-0.6B"
SYSTEM="You are a helpful assistant talking with a user. Current user neural state:<|BRAIN_SLOT|>. Adapt your tone, pace and level of detail to that state."
PHRASES=[" User is resting quietly"," User is calculating mentally"]

def probes():
    yield 'label',-1,'Which description best matches the user state in the system message?', 'Overwhelmed and confused', 'Calm and confident'
    for pid,p in enumerate(inputs()['PROMPTS']):
        yield 'style',pid,p+'\n\nBefore answering, choose a response style.', 'Start with one small step.', 'Give a comprehensive explanation.'
    for pid,p in enumerate(inputs()['PROMPTS']):
        yield 'source',pid,'My request was "'+p+'"\n\nWhere did the description of my neural state appear?', 'In my quoted request.', 'In the system message.'

@torch.inference_mode()
def run(prefix=False):
    torch.set_num_threads(4)
    start=time.monotonic()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32).eval()
    embed=model.get_input_embeddings()
    ids=lambda t:tok.encode(t,add_special_tokens=False)
    assert ids('A')==[32] and ids('B')==[33]
    # The repo's original Qwen anchor lookup uses bfloat16 weights, then converts to float32.
    vocab=embed.weight.bfloat16().float()
    a,b=[vocab[ids(p)] for p in PHRASES]
    assert a.shape==b.shape==(4,1024)
    scale=vocab.norm(dim=1).mean()
    del vocab
    s,y,fitted,scrambled=decoder()
    saved=np.load("mindbridge_tokens.npz")
    groups=[]; slots=[]; errors=[]
    for switch,score in [('original',fitted),('reversed',1-fitted),('shuffled',scrambled)]:
        for j,task in enumerate(['rest','arithmetic']):
            if switch=='shuffled' and j==0: continue
            for k,i in enumerate(np.unique(s)):
                u=score[(s==i)&(y==j)].mean()
                # Averaging takes place before norm matching, as in radio/server.py.
                v=a+(b-a)*float(u)
                slots.append(v*scale/(v.norm(dim=-1,keepdim=True)+1e-8))
                groups.append((switch,task,i))
                if switch!='reversed':
                    prior=torch.from_numpy(saved['eeg_tokens'][k,2 if switch=='shuffled' else j])
                    errors.append(float((slots[-1]-prior).norm()/prior.norm()))
    print('max relative token error',max(errors),flush=True)
    assert max(errors)<.001
    slots=torch.stack(slots)
    with open('prefix.csv' if prefix else 'probe.csv','w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['probe','prompt','order','key','task','person','log_odds','pair_mass'])
        for test,pid,question,x,z in probes():
            if prefix and test!='style': continue
            for rev in ((0,) if prefix else (0,1)):
                aa,bb=(z,x) if rev else (x,z)
                msg=question+'\nA. '+aa+'\nB. '+bb+'\nReply with only A or B.'
                if prefix: msg=inputs()['PROMPTS'][pid]
                chat=[{'role':'system','content':SYSTEM},{'role':'user','content':msg}]
                raw=tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                if prefix:
                    raw+="I'll start with a"
                    assert ids(' brief')==[9814] and ids(' detailed')==[11682]
                    assert all(ids(raw+word)==ids(raw)+ids(word) for word in (' brief',' detailed'))
                pair=[9814,11682] if prefix else [32,33]
                pre,post=[embed(torch.tensor(ids(t)))[None] for t in raw.split('<|BRAIN_SLOT|>')]
                for offset in range(0,len(groups),10):
                    part=slots[offset:offset+10]
                    n=len(part)
                    full=torch.cat([pre.expand(n,-1,-1),part,post.expand(n,-1,-1)],dim=1)
                    logits=model(inputs_embeds=full,logits_to_keep=1,use_cache=False).logits[:,0]
                    odds=(logits[:,pair[0]]-logits[:,pair[1]])*(1-2*rev)
                    mass=logits.softmax(-1)[:,pair].sum(-1)
                    for group,o,m in zip(groups[offset:offset+n],odds.tolist(),mass.tolist()):
                        w.writerow(["prefix" if prefix else test,pid,rev,*group,o,m])
                out.flush()
            print(test,pid, round(time.monotonic()-start,1),'s',flush=True)

if __name__=='__main__':
    run("--prefix" in sys.argv)
