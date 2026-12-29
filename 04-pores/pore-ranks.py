"""复核第 3.2.2 节、附录 A.4。Python 3，pandas 和 NumPy。在本目录运行即可。"""
from pathlib import Path
import pandas as pd
import numpy as np
import sys
here=Path(__file__).resolve().parent
def read(name):return pd.read_csv(here/(name+'.csv'),encoding='utf-8-sig')
f=read('regions')
assert len(f)==4018 and f.器号.nunique()==22 and f.视场.nunique()==23
p=f.标注=='P'
u=f.标注=='U'
m=f.灰度校正>=0.50
assert (p.sum(),u.sum(),(m&u).sum(),m.sum(),(p&m).sum())==(373,1560,470,886,341)
print("可判明区域的召回率与精确率",sum(p&m)/sum(p),sum(p&m)/sum(m&~u))
v=read('cutoffs').set_index('器号')
sums=f.assign(可辨孔数=p.astype(int),难辨区数=u.astype(int),达到阈值的难辨区数=(m&u).astype(int)).groupby('器号')[['可辨孔数','难辨区数','达到阈值的难辨区数']].sum()
out=v[['视场','测区数']].join(sums)
# 同一视场分母不变，HY1 两个视场分别计算后取中位数。按未修约的值排序。
assert f.groupby('视场').框像素.nunique().eq(1).all()
areas={}
for label,mask in [('人工可辨孔',p),('可辨孔加达阈值难辨区',p|(u&m)),('模型直接二分',m),('可辨孔加全部难辨区',p|u)]:
    by_frame=f.assign(hit=f.像素*mask).groupby(['器号','视场']).agg(total=('框像素','first'),num=('hit','sum'))
    frac=(100*by_frame.num/by_frame.total).groupby(level=0).median().loc[v.index]
    areas[label]=frac
    out[label+'面积占比（%）']=frac
    out[label+'名次']=frac.rank(method='average',ascending=False)
o=pd.DataFrame(areas)
print('中位数（%）',o.median().to_dict())
print('秩相关',o.rank().corr().iloc[0].to_dict())
expected=read('pore-ranks').set_index('器号')
pd.testing.assert_frame_equal(expected,out,check_dtype=False,check_exact=False,rtol=1e-9,atol=1e-10)
print('22 件逐件核对通过')
if '--save' in sys.argv:out.to_csv(here/'recalculated.csv',float_format='%.12g',encoding='utf-8-sig')

