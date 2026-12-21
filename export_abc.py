"""Export an existing flow for a separately supplied original BENCH."""
import sys
from build_site import Plain,ROOT,check
ops=['refactor','refactor -z','rewrite','rewrite -z','resub','resub -z','balance']
if __name__=='__main__':
    if len(sys.argv)!=3:sys.exit('python export_abc.py 1151 flow1151.abc')
    with (ROOT/'openabc_data/synthID2Vec.pickle').open('rb') as f:seq=Plain(f).load()[int(sys.argv[1])]
    check(len(seq)==20 and all(x in range(7) for x in seq),'invalid ID')
    with open(sys.argv[2],'x',encoding='ascii') as f:
        print('read_bench input.bench','strash',*(ops[i] for i in seq),'print_stats',sep='\n',file=f)
