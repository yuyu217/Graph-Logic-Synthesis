"""Independent verification of A inputs, every B trace, and final scores."""
from member_b import *
from collections import defaultdict
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def verify():
    cfg=json.loads((OUT/'frozen.json').read_text())
    check(cfg['sha256']==fingerprint(),'frozen files changed')
    check(cfg['eta']==float(min(rows(OUT/'validation_grid.csv'),key=lambda r:float(r['mean']))['eta']),'eta')
    for name,h in json.loads((OUT/'test_inputs.json').read_text()).items():
        check(digest({'test.csv':SET2/'test.csv','frozen.json':OUT/'frozen.json','for_B_test.json':ROOT/'A_output/for_B_test.json'}[name])==h,name)
    feat={r['design']:[float(v) for k,v in r.items() if k!='design'] for r in rows(ROOT/'A_output/graph_features.csv')}
    seen=set()
    for split in ('val','test'):
        data,R=load(split)
        sds=[statistics.pstdev(feat[d][i] for d in R) or 1 for i in range(6)]
        ans=defaultdict(dict)
        for r in rows(SET2/(split+'.csv')):
            d=r['design']; i=int(r['syn_id'])
            check(i not in ans[d],d)
            ans[d][i]=int(r['and_count'])
        check(set(data['targets'])==set(ans) and not seen.intersection(ans),'overlap')
        seen.update(ans)
        for d,t in data['targets'].items():
            sim={n:1/(1+math.dist([x/s for x,s in zip(feat[d],sds)],[x/s for x,s in zip(feat[n],sds)])) for n in R}
            ns=t['similar_circuits']
            check(len(ans[d])==1500 and list(ns)==sorted(sim,key=sim.get,reverse=True)[:3],d)
            for n,x in ns.items():
                check(abs(sim[n]-x['similarity'])<1e-9 and abs(sim[n]/sum(sim[k] for k in ns)-x['weight'])<1e-9,d)
        groups=defaultdict(list)
        for r in rows(OUT/f'{split}_trace.csv'):groups[r['design'],r['method'],int(r['seed'])].append(r)
        expected={(d,m,s) for d in ans for m in ('Random','Global','Fixed','Adaptive') for s in (SEEDS if m=='Random' else [0])}
        check(set(groups)==expected,'methods')
        snaps={(r['design'],r['method'],int(r['seed']),int(r['budget'])):r for r in rows(OUT/f'{split}_results.csv')}
        check(len(snaps)==4*len(groups),'budget')
        for (d,m,s),rs in groups.items():
            ids=[int(r['syn_id']) for r in rs]
            check(len(rs)==len(set(ids))==100,'budget/repeated ID')
            t=data['targets'][d]
            if m=='Random':check(ids==random.Random(s).sample(range(1500),100),s)
            if m=='Fixed':check(ids==t['fixed_ranking'][:100],d)
            if m=='Global':check(ids==data['global_ranking'][:100],d)
            best=math.inf
            ns=t['similar_circuits']
            w={n:x['weight'] for n,x in ns.items()}
            for j,r in enumerate(rs,1):
                i=ids[j-1]; y=ans[d][i]
                check(int(r['step'])==j and y==int(r['and_count']),'query')
                if y<best:best,winner=y,i
                check((best,winner)==(int(r['best_and']),int(r['best_id'])),'winner')
                if m in ('Adaptive','Fixed'):
                    if m=='Adaptive':check(i==rerank(R,w,ids[:j-1])[0],'ranking')
                    for k,n in enumerate(ns,1):
                        check(n==r[f'neighbor{k}'] and abs(w[n]-float(r[f'pre{k}']))<1e-10,'weight continuity')
                        w[n]=float(r[f'post{k}'])
                    check(abs(sum(w.values())-1)<1e-10 and min(w.values())>0,'weights')
                if j in BUDGETS:
                    a=snaps[d,m,s,j];opt=min(ans[d].values())
                    check(int(a['best_and'])==best and int(a['best_id'])==winner and int(a['optimum'])==opt and abs(float(a['gap_pct'])-100*(best-opt)/opt)<1e-9,'gap')
        for r in rows(OUT/f'{split}_summary.csv'):
            avg=statistics.mean(float(x['gap_pct']) for x in snaps.values() if x['budget']==r['budget'] and x['method']==r['method'])
            check(abs(avg-float(r['mean_gap_pct']))<1e-9,'summary')
        if split=='val':
            for r in rows(ROOT/'A_output/validation.csv'):
                a=snaps[r['design'],r['method'].title(),0,int(r['budget'])]
                check(int(a['best_and'])==int(r['best_found']),'A baseline')
        print('PASS',split,len(groups),'runs',len(groups)*100,'queries',len(snaps),'snapshots')
    check(len(set(R)|seen)==len(feat)==27,'design count')
if __name__=='__main__':verify()
