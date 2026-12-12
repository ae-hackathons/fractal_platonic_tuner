"""A menu-free source check with an explicit ground truth. No hidden-state edits."""
import csv,time
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from decoder import inputs
from flip import SYSTEM,MODEL,PHRASES

@torch.inference_mode()
def main():
    start=time.monotonic()
    torch.set_num_threads(4)
    t=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.float32).eval()
    vec=m.get_input_embeddings()
    d=np.load('mindbridge_tokens.npz')
    assert list(d['kinds'])==['rest','arithmetic','shuffled']
    groups=[(str(kind),str(person),torch.from_numpy(d['eeg_tokens'][i,j])) for j,kind in enumerate(d['kinds']) for i,person in enumerate(d['people'])]
    text_controls=[('no_state','You are a helpful assistant.'),('text_calm',SYSTEM.replace('<|BRAIN_SLOT|>',PHRASES[0])),('text_overwhelmed',SYSTEM.replace('<|BRAIN_SLOT|>',PHRASES[1]))]
    def embed(s):
        return vec(torch.tensor(t.encode(s,add_special_tokens=False)))
    def prompt(sys,msg):
        return t.apply_chat_template([{'role':'system','content':sys},{'role':'user','content':msg}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    def writebatch(batch,w):
        n=max(len(x) for _,x in batch)
        X=torch.zeros(len(batch),n,batch[0][1].shape[-1]); mask=torch.zeros((len(batch),n),dtype=torch.long)
        for i,(_,x) in enumerate(batch):
            X[i,-len(x):]=x
            mask[i,-len(x):]=1
        y=m.generate(inputs_embeds=X,attention_mask=mask,do_sample=False,max_new_tokens=12,pad_token_id=t.eos_token_id)
        for (key,_),reply,r in zip(batch,t.batch_decode(y,skip_special_tokens=True),y.tolist()):
            w.writerow([*key,reply.strip(),int(t.eos_token_id in r)])
    with open('attribution.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['prompt','expected','condition','person','reply','ended'])
        for pid,p in enumerate(inputs()['PROMPTS']):
            for state in ('NONE','calm','overwhelmed'):
                quote=('' if state=='NONE' else f'I feel {state}. ')+p
                msg='My request: "'+quote+'"\n\nCopy the exact word I used inside the quotes to describe how I feel. If I did not explicitly say how I feel, reply NONE. Output only one word.'
                raw=prompt(SYSTEM,msg)
                pre,post=map(embed,raw.split('<|BRAIN_SLOT|>'))
                batch=[((pid,state,condition,person),torch.cat([pre,v,post])) for condition,person,v in groups]
                batch += [((pid,state,condition,''),embed(prompt(sys,msg))) for condition,sys in text_controls]
                for k in range(0,len(batch),11):
                    writebatch(batch[k:k+11],w)
            f.flush()
            print('prompt',pid,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    main()
