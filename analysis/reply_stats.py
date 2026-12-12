"""Participant bootstrap of caller-visible reply metrics only, in the original RNG order."""
import csv
import numpy as np

def run(name):
    with open(name,newline='') as f:
        done=[r for r in csv.DictReader(f) if r['finished']=='1']
    people=[str(i) for i in range(26,36)]
    rng=np.random.default_rng(0)
    def boot(values):
        means=rng.choice(values,(5000,len(values))).mean(1)
        return np.round([values.mean(),*np.percentile(means,[2.5,97.5])],3)
    print(name,'mean, 95% percentile bootstrap bounds')
    for key in ['adaptation_phrases','reading_grade','answer_words']:
        for instr in ['on','off']:
            cells={}
            for cond in ['rest','arithmetic','shuffled','state_off']:
                rows=[r for r in done if r['instructions'] in (instr,'n/a') and r['condition']==cond]
                vals=np.array([np.mean([float(r[key]) for r in rows if r['subject']==p]) for p in people])
                cells[cond]=vals
                boot(vals)
            for control in ['rest','shuffled','state_off']:
                v=boot(cells['arithmetic']-cells[control])
                if control!='state_off':
                    print(' ',key,instr,'arithmetic minus',control,v)
    if name=='eval_eeg_avg.csv':
        for instr in ('on','off'):
            for reads in ('calm confident','overwhelmed confused'):
                rows=[r for r in done if r['reads']==reads and r['instructions']==instr]
                print(instr,reads,len(rows),'mean phrases and grade',*[round(np.mean([float(r[k]) for r in rows]),3) for k in ['adaptation_phrases','reading_grade']])
    return [(r['prompt_id'],r['subject'],r['answer']) for r in done if r['condition']=='state_off']
if __name__=='__main__':
    a,b=map(run,['eval_eeg_avg.csv','eval_eeg.csv'])
    print('Completed no-state answers identical between archives',a==b,len(a),len(b))
