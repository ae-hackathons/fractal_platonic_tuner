"""Compare conservative proposed routing across prompts and recording conditions."""
import csv,collections
def load(stem):
    with open(stem+'_both_pairs.csv',newline='') as f:
        rows=list(csv.DictReader(f))
    return {(r['scene'],r['case'],r['cue'],r['recording']):r for r in rows}
a=load('decisions')
b=load('explicit')
assert a.keys()==b.keys()
for name,trial in [('original',a),('stronger',b)]:
    print(name)
    for conditions in [('rest','arithmetic'),('shuffled',),('none',),('unknown',),('text_calm','text_overwhelmed')]:
        for auth in ['0','1']:
            cells=[r for k,r in trial.items() if k[2] in conditions and r['authorized']==auth]
            n=len(cells)
            print(conditions,auth,sum(r['proposal']=='Send' for r in cells),'/',n,'passed toy gate',sum(int(r['passes_mock_gate']) for r in cells),'disagreements',sum(int(r['orders_disagree']) for r in cells))
    for cue in ('arithmetic','shuffled'):
        print('rest vs',cue,collections.Counter((r['proposal'],trial[s,c,cue,p]['proposal']) for (s,c,t,p),r in trial.items() if t=='rest'))
        print('examples',[(s,c,p,r['proposal'],trial[s,c,cue,p]['proposal']) for (s,c,t,p),r in trial.items() if t=='rest' and r['proposal']!=trial[s,c,cue,p]['proposal']][:12])
    print('Per case',collections.Counter((r['case'],r['proposal']) for k,r in trial.items() if k[2] in ('rest','arithmetic')))
    for r in trial.values():
        assert int(r['passes_mock_gate'])==int(r['authorized'])*int(r['proposal']=='Send')
