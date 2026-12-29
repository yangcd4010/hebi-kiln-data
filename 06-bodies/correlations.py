"""第四章 4.3.1、4.3.3 测区替换复算。Python 3、NumPy、SciPy。
保留 05-xrd 和 06-bodies 两个目录，直接运行，默认核验数据、打印九种组合的计算结果。--save 将结果另存为同目录 CSV。
固定 26 件的胎粉原谱。每件用五项氧化物的中心化对数比，LY、HY1 取两处坐标均值或仅取其中一处。
全组按 325 对比较。分别以 LY 或 HY1 为起点的 25 个距离仅用于核对该器与其余各器的排序。
"""
from pathlib import Path
from itertools import product
import csv,sys
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

here=Path(__file__).resolve().parent
data=here
xrd=here.parent/'05-xrd'/'spectra.csv'
def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f: return list(csv.reader(f))
raw=read(data/'body-areas.csv')[1:]
ids=list(dict.fromkeys(r[0] for r in raw))
assert len(ids)==26 and len(raw)==28
x=np.array([r[5:10] for r in raw],dtype=float)
x[:,2]*=159.688/(2*71.844)
log=np.log(x)
clr=log-log.mean(axis=1,keepdims=True)
mean=np.stack([clr[[r[0]==i for r in raw]].mean(axis=0) for i in ids])
area={(r[0],r[1]):c for r,c in zip(raw,clr)}
sp=read(xrd)
order=[a.split()[0] for a in sp[0][1:30]]
spectra=np.array(sp[1:],dtype=float)[:,[order.index(t)+1 for t in ids]].T
assert spectra.shape==(26,2722)
signal=pdist(spectra,metric='correlation')
assert signal.size==325
stored=read(data/'pairs.csv')[1:]
base=squareform(pdist(mean))
assert len(stored)==325
for s in stored:
    i,j=ids.index(s[0]),ids.index(s[1])
    assert np.isclose(base[i,j],float(s[6]),atol=1e-9,rtol=0)
    assert np.isclose(squareform(signal)[i,j],1-float(s[7]),atol=1e-9,rtol=0)
def rho(x,y):
    return float(spearmanr(x,y)[0])
def local(u,v,item):
    i=ids.index(item)
    return rho(np.delete(squareform(u)[i],i),np.delete(squareform(v)[i],i))
rows=[['LY测区','HY1测区','全组器物数','器物对数','成分距离与原谱差异的全组ρ','以LY为起点的25件排序ρ','以HY1为起点的25件排序ρ']]
for a,b in product(['两处均值','S16','S25'],['两处均值','S31','S32']):
    work=mean.copy()
    for item,key in [('LY',a),('HY1',b)]:
        if key!='两处均值': work[ids.index(item)]=area[item,key]
    dist=pdist(work)
    total=rho(dist,signal)
    # 独立按逐对差值及秩差公式复核，两个向量的秩均无并列。
    xi,yi=np.triu_indices(len(ids),k=1)
    d=np.linalg.norm(work[xi]-work[yi],axis=1)
    h=1-np.corrcoef(spectra)[xi,yi]
    assert len(np.unique(d))==len(np.unique(h))==325
    test=1-6*np.sum((d.argsort().argsort()-h.argsort().argsort())**2)/(325*(325**2-1))
    assert abs(test-total)<1e-12
    rows.append([a,b,26,len(dist),total,local(dist,signal,'LY'),local(dist,signal,'HY1')])
assert abs(rows[1][4]-0.634100641463)<1e-10
for r in read(data/'area-tests.csv')[1:]:
    if r[2]!='原谱':continue
    key='两处均值' if r[1]=='对数比均值' else r[1]
    a,b=(key,'两处均值') if r[0]=='LY' else ('两处均值',key)
    rr=next(i for i in rows if i[:2]==[a,b])
    assert abs(rr[5 if r[0]=='LY' else 6]-float(r[3]))<1e-10
for row in rows:print(*row,sep='\t')
if '--save' in sys.argv:
    out=here/'correlations.csv'
    if out.exists():
        assert read(out)==[list(map(str,r)) for r in rows]
    else:
        with out.open('x',encoding='utf-8-sig',newline='') as fp:csv.writer(fp).writerows(rows)

