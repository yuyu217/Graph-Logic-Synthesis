"""Offline course-v1.1 set2 experiment, Python 3.11 with NumPy."""
from pathlib import Path
import argparse,csv,pickle,zipfile,collections,hashlib,random,sys
import numpy as np

OPS=['refactor','refactor -z','rewrite','rewrite -z','resub','resub -z','balance']
def require(ok,msg):
    if not ok: raise ValueError(msg)
class Plain(pickle.Unpickler):
    def find_class(self,m,k): raise ValueError((m,k))
class Tensors(Plain):
    # Only for the exact CPU LongStorage archive distributed in this course.
    def find_class(self,m,k):
        return {('torch','LongStorage'):'long',('collections','OrderedDict'):collections.OrderedDict,
                ('torch._utils','_rebuild_tensor_v2'):self.tensor}[m,k]
    def persistent_load(self,t):
        tag,kind,i,dev,n=t
        require(tag=='storage' and kind=='long' and dev=='cpu','archive')
        return self.z.read('design_graphs/data/'+i)
    def tensor(self,buf,start,shape,strides,*args):
        return np.ndarray(shape,dtype='<i8',buffer=buf,offset=start*8,strides=tuple(x*8 for x in strides))
def graphs(p):
    require(hashlib.sha256(p.read_bytes()).hexdigest()=='b0d7ad39f2ec492311b206ba804dab1f6483ef1a43126828d0f07f907967d87a','graph version mismatch')
    with zipfile.ZipFile(p) as z,z.open('design_graphs/data.pkl') as f:
        reader=Tensors(f)
        reader.z=z
        return reader.load()
# Independent check of A's supplied features. Count fanout of signal sources.
def verify():
    root=Path(__file__).resolve().parent
    data=graphs(root/'openabc_data/design_graphs.pt')
    with (root/'A_output/graph_features.csv').open(encoding='utf-8-sig') as f: expected={r['design']:r for r in csv.DictReader(f)}
    require(set(expected)==set(data),'designs')
    for d,g in data.items():
        recv,src=g['edge_index']
        n=len(g['node_type'])
        m=len(src)
        flags=g['edge_type']
        require(np.array_equal(np.bincount(recv,weights=flags,minlength=n),g['ninv']),'flags')
        out=np.bincount(src,minlength=n)
        # Reverse-edge Kahn traversal from sinks. The longest path length is invariant.
        offsets=[0]+np.bincount(recv,minlength=n).cumsum().tolist()
        nbr=src[np.argsort(recv)].tolist()
        pending=out.tolist()
        q=np.flatnonzero(out==0).tolist()
        depths=[0]*n
        for v in q:
            for u in nbr[offsets[v]:offsets[v+1]]:
                depths[u]=max(depths[u],depths[v]+1)
                pending[u]-=1
                if not pending[u]:q.append(u)
        require(len(q)==n,d)
        row=[n,m,2*m/n,max(depths),max(out),flags.mean()]
        require(np.allclose(row,[float(v) for k,v in expected[d].items() if k!='design'],rtol=0,atol=1e-10),d)
    print('PASS 27 graphs x 6 features')
if __name__=='__main__':verify()
