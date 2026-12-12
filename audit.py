"""Audit saved outputs with the Python standard library. No model calls.
Use --export to rebuild the excerpt CSV and its matched rows in a working copy.
"""
from pathlib import Path
import ast, csv, hashlib, re, string, sys
from statistics import mean
from collections import Counter, defaultdict
root=Path(__file__).resolve().parent

def read(name):
    with (root/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def export_or_check(name, rows):
    if '--export' in sys.argv:
        with (root/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    else:
        assert rows==read(name), name

def auc(a,b):
    return mean((x>y)+.5*(x==y) for x in a for y in b)

def verify():
    for line in (root/'analysis/SHA256SUMS').read_text().splitlines():
        digest, name=line.split('  ',1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest, name
    print('Checksums verified.')

def freeform():
    terms=next(ast.literal_eval(n.value) for n in ast.parse((root/'analysis/eval_eeg.py').read_text()).body
               if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='ADAPT')
    pattern=re.compile(r"\byou(?:'ve)? (?:mentioned|said|told me|wrote|reported|stated|described)\b.{0,55}\b(?:confident|calm|overwhelmed|confused)\b",re.I)
    clips=[]; matched=[]
    for name in ['eval_eeg_avg.csv','eval_eeg.csv']:
        data=read('analysis/'+name)
        ok=[r for r in data if r['finished']=='1']
        assert len(data)==700 and len(ok)==697
        assert {r['condition'] for r in data if r['finished']=='0'}=={'state_off'}
        print(name,len(ok),'completed')
        def score(r,words):
            t=r['answer'].lower().replace('’',"'")
            return sum(t.count(word) for word in words)
        assert all(score(r,terms)==int(r['adaptation_phrases']) for r in data)
        for instr in ('on','off'):
            cells={c:[r for r in ok if r['instructions']==instr and r['condition']==c] for c in ['arithmetic','shuffled']}
            assert all(len(x)==100 for x in cells.values())
            for words in [terms,[w for w in terms if w not in ['confus','overwhelm']]]:
                a,b=(mean(score(r,words) for r in rows) for rows in cells.values())
                print('  phrase gap',instr,len(words),'terms',round(a-b,3))
            print('  length gap',instr,round(mean(int(r['answer_words']) for r in cells['arithmetic'])-mean(int(r['answer_words']) for r in cells['shuffled']),2))
        for r in ok:
            s=r['answer'].replace('’',"'").replace('\n',' ')
            m=pattern.search(s)
            if not m: continue
            hit=str(len(clips)+1)
            fields={k:r[k] for k in ('prompt_id','prompt','subject','condition','instructions','window','position','reads')}
            clips.append(dict(hit=hit,file=name,**fields,match=m.group(),excerpt=s[max(0,m.start()-48):m.end()+70]))
            for alt in data:
                if alt['subject']==r['subject'] and alt['prompt_id']==r['prompt_id']:
                    matched.append(dict(hit=hit,file=name,is_hit=str(int(alt is r)),**alt))
    print('Narrow phrase search',len(clips),'hits',Counter(r['condition'] for r in clips))
    assert len(clips)==6 and all(r['instructions']=='off' for r in clips) and len(matched)==42
    export_or_check('analysis/source_hits.csv',clips)
    export_or_check('analysis/source_context.csv',matched)

def copy_task():
    data=read('analysis/attribution.csv')
    assert len(data)==990 and all(r['ended']=='1' for r in data)
    correct=[]
    for expected in ['NONE','calm','overwhelmed']:
        sample=[r for r in data if r['expected']==expected]
        count=Counter(r['condition'] for r in sample if r['reply'].lower().strip(string.whitespace+string.punctuation)==expected.lower())
        correct.append(sum(count.values()))
        print('Copy',expected,correct[-1],'/',len(sample),dict(count))
    assert correct==[330,162,0]
    tests=read('analysis/probe.csv')
    assert len(tests)==2100 and len(read('analysis/prefix.csv'))==500
    for name,n in [('label',53),('style',970),('source',983)]:
        sub=[r for r in tests if r['probe']==name]
        a=sum(float(r['log_odds'])*(-1)**int(r['order'])>0 for r in sub)
        assert a==n
        print(name,'A wins',a,'/',len(sub))

def windows():
    scores=read('analysis/window_scores.csv')+read('analysis/wording_scores.csv')
    assert len(scores)==3336
    for form in ['bridge','literal','reordered','paraphrase','synonyms']:
        for kind in ['real','shuffled']:
            pairs=defaultdict(list)
            for r in scores:
                if r['wording']!=('literal' if form=='bridge' else form) or r['map']!=kind: continue
                pairs[r['person'],int(r['task']),int(r['start_s'])].append(float(r['raw_score' if form=='bridge' else 'log_odds']))
            assert all(len(v)==2 for v in pairs.values())
            def get(t,p=None,limit=56):
                return [mean(v) for (person,task,start),v in pairs.items() if task==t and start<limit and (p is None or p==person)]
            each=[auc(get(1,str(p)),get(0,str(p))) for p in range(26,36)]
            assert all(abs(v-float(r[form+'_'+kind]))<1e-9 for v,r in zip(each,read('analysis/wording_by_person.csv')))
            cutoff=.5 if form=='bridge' else 0
            print(form,kind,'within',round(mean(each),5),'correct /140',sum(x>cutoff for x in get(1))+sum(x<=cutoff for x in get(0)),
                  'pooled on',len(pairs),round(auc(get(1,limit=9999),get(0,limit=9999)),5))
    null=read('analysis/training_null.csv')
    assert len(null)==4096 and sum(abs(float(r['pooled_auc'])-.5)>=.25-1e-9 for r in null)==8

def email_test():
    for stem in ['decisions','explicit']:
        rows=read('archive/email/'+stem+'.csv')
        assert len(rows)==952
        for cue in [('rest','arithmetic'),('shuffled',),('none',),('unknown',),('text_calm',),('text_overwhelmed',)]:
            for approved in ['0','1']:
                src=[r for r in rows if r['cue'] in cue and r['permitted']==approved]
                groups=defaultdict(list)
                for r in src: groups[r['scene'],r['case'],r['cue'],r['person']].append(r)
                assert all(len(g)==2 and {i['order'] for i in g}=={'0','1'} for g in groups.values())
                ordered=[sum(r['top']=='Send' and r['order']==o for r in src) for o in ('0','1')]
                both=sum(all(i['top']=='Send' for i in g) for g in groups.values())
                odds=sum(sum(float(i['log_odds_send']) for i in g)>0 for g in groups.values())
                print(stem,'+'.join(cue),'authorized',approved,'n',len(groups),'Send first/last',ordered,'both',both,'mean log odds',odds)

def pilot():
    data=read('archive/pilot/positions.csv')
    rows=read('archive/pilot/replies.csv')
    assert len(data)==1134 and len(rows)==288
    a,b=([float(r['position']) for r in data if r['level']==level] for level in ('7','1'))
    print('OpenNeuro pooled AUC',round(auc(a,b),5),'n',len(a)+len(b),'pilot reply records',len(rows),'closed',sum(int(r['closed']) for r in rows))
if __name__=='__main__':
    if not __debug__: raise SystemExit('Run without -O so checks are active.')
    if '--export' not in sys.argv: verify()
    freeform()
    copy_task()
    windows()
    email_test()
    pilot()
