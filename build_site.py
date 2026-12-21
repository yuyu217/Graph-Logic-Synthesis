from audit import rows,ROOT,OUT,check
import json,pickle,hashlib
class Plain(pickle.Unpickler):
    def find_class(self,m,n):raise ValueError('Unexpected pickle type')
def build():
    with (ROOT/'openabc_data/synthID2Vec.pickle').open('rb') as f:s=Plain(f).load()
    seq=[s[i] for i in range(1500)]
    check(all(len(x)==20 and set(x)<=set(range(7)) for x in seq),'sequence')
    demo={}
    for split in ('val','test'):
        for r in rows(OUT/f'{split}_results.csv'):
            demo.setdefault(r['design'],dict(split=split,opt=int(r['optimum']),series={}))
        for r in rows(OUT/f'{split}_trace.csv'):
            d=demo[r['design']]
            key=r['method']+r['seed']
            x=[int(r[k]) for k in ['syn_id','and_count','best_id','best_and']]
            if r['neighbor1']:
                d['names']=[r['neighbor'+k] for k in '123']
                x.extend(round(float(r[f+k]),7) for f in ('pre','agreement','post') for k in '123')
            d['series'].setdefault(key,[]).append(x)
    data=[demo,seq,rows(OUT/'test_summary.csv'),rows(ROOT/'A_output/ablation_v2/summary.csv'),rows(ROOT/'A_output/graph_features.csv')]
    payload=json.dumps(data,separators=(',',':')).replace('<',r'\u003c')
    (ROOT/'index.html').write_text((ROOT/'template.html').read_text(encoding='utf8').replace('__PAYLOAD__',payload),encoding='utf8')
if __name__=='__main__':build()
