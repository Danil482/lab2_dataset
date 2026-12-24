"""Compare saved R4 and G2 predictions on the same within-campaign pairs."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from kairos_outreach.data import load_pairs
from r4 import CELLS, groups
from kairos_outreach.metric import campaign_counts, within_campaign_auc_ci


OUT = Path("results/g2")
BASE = {split: OUT / f"R4_{split}.csv" for split in ("val", "test")}


def evaluate():
    d = load_pairs()
    train=d[d.split=='train'].groupby('campaign').label.agg(['size','sum'])
    biggest=(train['sum']*(train['size']-train['sum'])).nlargest(4).index
    result,breakdown=[],[]
    for split,path in BASE.items():
        q=d[d.split==split].reset_index(drop=True)
        y=q.label.to_numpy()
        def get(f):
            v=pd.read_csv(f).set_index('pair',verify_integrity=True).score
            assert set(q.pair)==set(v.index) and np.isfinite(v.to_numpy()).all()
            return v.loc[q.pair].to_numpy()
        r4,g2 = get(path),get(OUT/f'G2_{split}.csv')
        groups_id=groups(q).groupby(['campaign',*CELLS['full']]).ngroup().to_numpy()
        degree=q.groupby('person').campaign.transform('size').to_numpy()
        ab=[]
        for ids in q.groupby('campaign').indices.values():
            p,n=ids[y[ids]==1],ids[y[ids]==0]
            if p.size and n.size:
                ab.append(np.stack([np.repeat(p,n.size),np.tile(n,p.size)]))
        a,b=np.concatenate(ab,axis=1)
        cid,keys=pd.factorize(q.campaign.to_numpy()[a],sort=True)
        n=np.bincount(cid)
        assert len(a)=={'val':3020,'test':3515}[split]
        assert len(keys)=={'val':34,'test':38}[split]
        def check(scores):
            credit=(scores[a]>scores[b])+.5*(scores[a]==scores[b])
            official=campaign_counts(y,scores,q.campaign).loc[keys]
            np.testing.assert_array_equal(n,official.twos)
            np.testing.assert_array_equal(np.bincount(cid,weights=credit),official.concordant)
            auc,lo,hi,_=within_campaign_auc_ci(y,scores,q.campaign)
            np.testing.assert_allclose(auc,credit.mean(),rtol=0,atol=1e-14)
            return credit,lo,hi
        x,xlo,xhi=check(r4)
        z,zlo,zhi=check(g2)
        delta=z-x
        changes=np.bincount(cid,weights=delta)
        loo=(delta.sum()-changes)/(len(a)-n)
        draws=np.random.default_rng(42).integers(len(keys),size=(5000,len(keys)))
        lo,hi=np.quantile(changes[draws].sum(1)/n[draws].sum(1),[.025,.975])
        result.append(dict(split=split,rows=len(q),people=q.person.nunique(),replies=int(y.sum()),
                           campaigns=len(n),pairs=len(a),r4=x.mean(),g2=z.mean(),delta=delta.mean(),
                           low=lo,high=hi,r4_low=xlo,r4_high=xhi,g2_low=zlo,g2_high=zhi,
                           r4_credit=x.sum(),g2_credit=z.sum(),net=delta.sum(),
                           better=int((changes>0).sum()),worse=int((changes<0).sum()),
                           min_loo=loo.min(),max_loo=loo.max()))
        same=groups_id[a]==groups_id[b]
        mult=(degree[a]>1).astype(int)+(degree[b]>1)
        assert same.sum()=={'val':1067,'test':1172}[split]
        assert (delta[mult==0]==0).all()
        for kind,mask in [('same',same),('different',~same),('equal_count',degree[a]==degree[b]),
                          ('both_single',mult==0),('one_multi',mult==1),('both_multi',mult==2),
                          ('without4',~np.isin(keys,biggest)[cid])]:
            breakdown.append(dict(split=split,subset=kind,n=int(mask.sum()),r4=x[mask].mean(),
                                  g2=z[mask].mean(),delta=delta[mask].mean(),net=delta[mask].sum()))
    for out,rows in [('scores',result),('slices',breakdown)]:
        df=pd.DataFrame(rows)
        df.to_csv(OUT/(out+'.csv'),index=False)
        print(df.round(6).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(1):
        evaluate()
