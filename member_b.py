"""Set 2 / AND minimization. Python 3.11+, no external dependencies."""
import csv,json,math,random,statistics,hashlib,sys,platform
from pathlib import Path
from read_for_B import read_inputs,training_ranks,rerank,make_query,SET2,ROOT
OUT=ROOT/'B_output'
BUDGETS=(10,30,50,100)
SEEDS=range(1,31)
GRID=(0.25,0.5,1.0,2.0,4.0)
def check(ok,msg):
    if not ok: raise ValueError(msg)
def save(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def load(split):
    data=read_inputs(split)
    R=training_ranks()
    check(len(R)==14 and len(data['targets'])=={'val':4,'test':9}[split] and data['split']==split,'split')
    check(sorted(range(1500),key=lambda i:sum(r[i] for r in R.values()))==data['global_ranking'],'global')
    for d,t in data['targets'].items():
        ns=t['similar_circuits']
        w={n:x['weight'] for n,x in ns.items()}
        check(d not in R and len(w)==3 and min(w.values())>0 and abs(sum(w.values())-1)<1e-9,d)
        for n,x in ns.items():
            check(sorted(range(1500),key=R[n].__getitem__)==x['ranking'],n)
        check(rerank(R,w)==t['fixed_ranking'],d)
    return data,R
def search(d,t,global_order,R,method,seed,eta,query):
    # The only access to target outcomes is the budgeted query.
    w={n:v['weight'] for n,v in t['similar_circuits'].items()}
    prior=w.copy()
    if method=='Random': order=random.Random(seed).sample(range(1500),100)
    if method=='Global': order=global_order
    if method=='Fixed': order=t['fixed_ranking']
    history={}
    best=math.inf
    for step in range(1,101):
        sid=rerank(R,w,history)[0] if method=='Adaptive' else order[step-1]
        y=query(sid)
        if y<best: best,winner=y,sid
        before=w.copy()
        score=dict.fromkeys(w,0.0)
        if method=='Adaptive' and history:
            # Compare the newest result with all previous observations.
            # Agreement gives +1, disagreement -1, ties 0.
            for n in w:
                products=[(y-old)*(R[n][sid]-R[n][i]) for i,old in history.items()]
                score[n]=sum((v>0)-(v<0) for v in products)/len(products)
            raw={n:w[n]*math.exp(eta*score[n]) for n in w}
            total=sum(raw.values())
            w={n:.95*raw[n]/total+.05*prior[n] for n in w}
        history[sid]=y
        row=dict(design=d,method=method,seed=seed,step=step,syn_id=sid,and_count=y,best_id=winner,best_and=best)
        if method in ('Adaptive','Fixed'):
            for j,n in enumerate(w,1):
                row.update({f'neighbor{j}':n,f'pre{j}':before[n],f'agreement{j}':score[n],f'post{j}':w[n]})
        yield row
def run(split,eta,methods):
    data,R=load(split)
    trace=[]
    for d,t in data['targets'].items():
        for m in methods:
            for seed in (SEEDS if m=='Random' else [0]):
                trace.extend(search(d,t,data['global_ranking'],R,m,seed,eta,make_query(d,100,split)))
    # Score only after completing all trajectories.
    optimum={}
    with (SET2/(split+'.csv')).open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            d=r['design']
            optimum[d]=min(optimum.get(d,math.inf),int(r['and_count']))
    results=[]
    for r in trace:
        if r['step'] in BUDGETS:
            opt=optimum[r['design']]
            results.append(dict(split=split,design=r['design'],method=r['method'],seed=r['seed'],budget=r['step'],best_id=r['best_id'],best_and=r['best_and'],optimum=opt,gap_pct=100*(r['best_and']-opt)/opt))
    summary=[]
    for m in methods:
        for b in BUDGETS:
            gaps=[r['gap_pct'] for r in results if r['method']==m and r['budget']==b]
            summary.append(dict(split=split,method=m,budget=b,mean_gap_pct=statistics.mean(gaps),optimal_rate_pct=100*gaps.count(0)/len(gaps)))
    return trace,results,summary
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fingerprint():
    return {p.name:digest(p) for p in [Path(__file__),ROOT/'read_for_B.py',ROOT/'A_output/for_B_val.json',SET2/'train.csv',SET2/'val.csv']}
def main(stage):
    OUT.mkdir(exist_ok=True)
    config=OUT/'frozen.json'
    if stage=='val':
        grid=[]
        for e in GRID:
            _,_,summary=run('val',e,['Adaptive'])
            grid.append(dict(eta=e,**{f'gap_{r["budget"]}':r['mean_gap_pct'] for r in summary},mean=statistics.mean(r['mean_gap_pct'] for r in summary)))
        eta=min(grid,key=lambda x:(x['mean'],x['eta']))['eta']
        save(OUT/'validation_grid.csv',grid)
        cfg=dict(model='D',eta=eta,prior_mix=.05,budgets=BUDGETS,random_seeds=[1,30],python=platform.python_version(),sha256=fingerprint())
        config.write_text(json.dumps(cfg,indent=2))
    else:
        cfg=json.loads(config.read_text())
        check(cfg['sha256']==fingerprint(),'Run val again: inputs or code changed')
        eta=cfg['eta']
    print(stage,'eta',eta)
    rows=run(stage,eta,['Adaptive','Fixed','Global','Random'])
    for name,values in zip(['trace','results','summary'],rows):save(OUT/f'{stage}_{name}.csv',values)
    if stage=='test':
        (OUT/'test_inputs.json').write_text(json.dumps({p.name:digest(p) for p in [config,SET2/'test.csv',ROOT/'A_output/for_B_test.json']},indent=2))
    for r in rows[2]:print(r['method'],r['budget'],round(r['mean_gap_pct'],5))
if __name__=='__main__':
    if sys.argv[1:] not in (['val'],['test']):sys.exit('python member_b.py val | test')
    main(sys.argv[1])
