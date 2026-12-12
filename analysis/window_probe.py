"""Fractal Platonic Tuner, exploratory window-level tests. Local model only.
Run from the project root with decoder.py, flip.py and the original feature file.
"""
import csv,time,sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from decoder import decoder
from flip import MODEL,SYSTEM,PHRASES

def load():
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32).eval()
    embed=model.get_input_embeddings()
    ids=lambda t:tok.encode(t,add_special_tokens=False)
    assert ids('A')==[32] and ids('B')==[33]
    vocab=embed.weight.bfloat16().float()
    a,b=[vocab[ids(t)] for t in PHRASES]
    norm=vocab.norm(dim=1).mean()
    del vocab
    def blend(scores):
        z=torch.tensor(scores,dtype=torch.float32)[:,None,None]
        v=a+(b-a)*z
        return v*norm/(v.norm(dim=-1,keepdim=True)+1e-8)
    def evaluate(chat,slots,options=(32,33),tail=''):
        raw=tok.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,enable_thinking=False)+tail
        pre,post=[embed(torch.tensor(ids(t)))[None] for t in raw.split('<|BRAIN_SLOT|>')]
        outputs=[]
        for v in slots.split(10):
            n=len(v)
            x=torch.cat([pre.expand(n,-1,-1),v,post.expand(n,-1,-1)],dim=1)
            logits=model(inputs_embeds=x,logits_to_keep=1,use_cache=False).logits[:,0]
            vals=logits[:,list(options)]
            mass=vals.logsumexp(1)-logits.logsumexp(1)
            outputs.extend(zip((vals[:,0]-vals[:,1]).tolist(),mass.exp().tolist()))
        return outputs
    return ids,blend,evaluate

@torch.inference_mode()
def run(more=False):
    start=time.monotonic()
    ids,blend,evaluate=load()
    people,y,real,sham=decoder()
    times=np.load('registers_eegmat.npz')['start'][-len(y):]
    for i in np.unique(people):
        for k in [0,1]:
            t=times[(people==i)&(y==k)]
            assert np.array_equal(t,8*np.arange(len(t)))
    # Use all 277 windows. Fixed primary comparison uses 7 matched eight-second
    # windows from the start of each file per person for symmetric swaps.
    forms=[('literal','Overwhelmed and confused','Calm and confident'),('paraphrase','Struggling to keep up','At ease and self-assured')]
    if more:
        # Added once the first paraphrase result was known. Keep only the matched 140.
        forms=[('reordered','Confused and overwhelmed','Confident and calm'),('synonyms','Overloaded and bewildered','Relaxed and self-assured')]
        people,y,real,sham,times=[v[times<56] for v in (people,y,real,sham,times)]
        assert len(y)==140
    banks=np.concatenate([real,sham])
    slots=blend(banks)
    assert torch.allclose(slots.norm(dim=2),slots.norm(dim=2).mean(),rtol=1e-5)
    print('shape',slots.shape,'time',time.monotonic()-start,flush=True)
    with open('wording_scores.csv' if more else 'window_scores.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['wording','order','map','person','task','start_s','raw_score','log_odds','mass_AB'])
        for form,pos,neg in forms:
            for rev in (0,1):
                a,b=(neg,pos) if rev else (pos,neg)
                msg=f'Which description best matches the user state in the system message?\nA. {a}\nB. {b}\nReply with only A or B.'
                chat=[{'role':'system','content':SYSTEM},{'role':'user','content':msg}]
                out=evaluate(chat,slots)
                for ix,(v,mass) in enumerate(out):
                    j=ix%len(y)
                    w.writerow([form,rev,'real' if ix<len(y) else 'shuffled',people[j],int(y[j]),int(times[j]),banks[ix],v*(-1)**rev,mass])
                f.flush()
                print(form,rev,'elapsed',round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    run("--more" in sys.argv)
