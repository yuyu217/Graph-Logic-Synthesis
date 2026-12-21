"""Recompute weight updates, hit rates and selected claims for the reported run."""
from collections import defaultdict
from math import exp, isclose
from audit import rows
from member_b import OUT, check
from read_for_B import read_inputs, training_ranks

def close(x, y):
    check(isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10), (x,y))

def verify():
    ranks = training_ranks()
    runs = defaultdict(list)
    for split in ('val','test'):
        cases = read_inputs(split)['targets']
        for r in rows(OUT/f'{split}_trace.csv'):
            if r['method'] != 'Random':
                runs[r['design'],r['method']].append(r)
        for d,c in cases.items():
            neighbors = list(c['similar_circuits'])
            prior = [c['similar_circuits'][n]['weight'] for n in neighbors]
            weights = prior[:]
            prev = []
            for r in runs[d,'Adaptive']:
                sid, y = int(r['syn_id']), int(r['and_count'])
                raw = []
                for j, n in enumerate(neighbors,1):
                    close(weights[j-1], r[f'pre{j}'])
                    diffs = [(y-z)*(ranks[n][sid]-ranks[n][i]) for i,z in prev]
                    score = (sum(x>0 for x in diffs)-sum(x<0 for x in diffs))/max(len(prev),1)
                    close(score, r[f'agreement{j}'])
                    raw.append(weights[j-1]*exp(0.25*score))
                weights = [0.95*u/sum(raw)+0.05*w for u,w in zip(raw,prior)] if prev else prior[:]
                for j, w in enumerate(weights,1):
                    close(w, r[f'post{j}'])
                prev.append((sid,y))
            check(len(prev)==100,d)
        scores = rows(OUT/f'{split}_results.csv')
        for r in rows(OUT/f'{split}_summary.csv'):
            g = [s for s in scores if s['budget']==r['budget'] and s['method']==r['method']]
            close(100*sum(s['best_and']==s['optimum'] for s in g)/len(g),r['optimal_rate_pct'])
    for split,d,i,rank,step in [('val','iir',825,61,18),('test','aes_secworks',1151,272,42),
            ('test','aes_xcrypt',676,102,95),('test','bp_be',173,50,59),('test','jpeg',197,164,None)]:
        c = read_inputs(split)['targets'][d]
        found = next((int(r['step']) for r in runs[d,'Adaptive'] if int(r['syn_id'])==i),None)
        check(c['fixed_ranking'].index(i)+1==rank and found==step,d)
        print(d,'ID',i,'Fixed rank',rank,'Adaptive first query',found or 'not in 100')
    check(runs['jpeg','Global'][26]['syn_id']=='197','jpeg global')
    check([ranks[n][173] for n in ('aes','fpu','dynamic_node')]==[7,557,1],'bp_be')
    for d,t,n,p in [('bp_be',50,'fpu',50.34),('bp_be',59,'fpu',27.12),('aes_secworks',42,'aes',77.54)]:
        r=runs[d,'Adaptive'][t-1]
        val=next(float(r['pre'+k]) for k in '123' if r['neighbor'+k]==n)
        close(round(100*val,2),p)
    print('PASS weights, optimal rates, case studies')

if __name__=='__main__':
    verify()
