"""Reproduce the Dreaddit experiment. No external API or original posts in outputs."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
from pathlib import Path
import sys, hashlib, zipfile, json, platform
from urllib.request import urlopen
from tempfile import NamedTemporaryFile
from shutil import copyfileobj
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (confusion_matrix, f1_score,roc_auc_score, average_precision_score)
from threadpoolctl import threadpool_limits

# All calculations use float64. No labels from the test split enter training.
URL='https://www.cs.columbia.edu/~eturcan/data/dreaddit.zip'
SHA='6c7d8859764231cca47410d6995d8941ac45b08a446a561923fd73b34f3f61cb'
DOMAINS={'abuse':['domesticviolence','survivorsofabuse'],'anxiety':['anxiety','stress'],
         'financial':['almosthomeless','assistance','food_pantry','homeless'],
         'ptsd':['ptsd'],'social':['relationships']}
SEED=42
def readfiles(path):
    if not path.exists():
        # Check the official archive before moving it to the destination.
        with urlopen(URL,timeout=60) as r, NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            copyfileobj(r,tmp)
        download=Path(tmp.name)
        if hashlib.sha256(download.read_bytes()).hexdigest()!=SHA:
            download.unlink()
            raise ValueError('Archive differs from reference. Inspect the source before use.')
        download.replace(path)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA, 'Unexpected archive: verify version'
    with zipfile.ZipFile(path) as z:
        a,b=[pd.read_csv(z.open('dreaddit-'+name+'.csv'),usecols=['text','post_id','subreddit','label','confidence']) for name in ('train','test')]
    for x in [a,b]:
        x['key']=x.text.str.lower().str.split().str.join(' ')
        x['domain']=x.subreddit.map({s:k for k,subs in DOMAINS.items() for s in subs})
        x['length']=x.text.str.split().str.len()
        assert x[['key','post_id','domain','label']].notna().all().all()
    assert not set(a.post_id)&set(b.post_id)
    print('raw:',a.shape,b.shape,a.label.sum(),b.label.sum(),a.post_id.nunique(),b.post_id.nunique())
    print('duplicate texts train,test,cross:',a.key.duplicated().sum(),b.key.duplicated().sum(),a.key.isin(b.key).sum())
    a=a[~a.key.isin(b.key)].copy()
    ambig=a.groupby('key').label.transform('nunique')>1
    print('conflict groups, rows:',a.loc[ambig,'key'].nunique(),ambig.sum())
    a=a[~ambig]
    print('further duplicates:',a.key.duplicated().sum())
    a=a.drop_duplicates('key').reset_index(drop=True)
    assert a.key.is_unique and b.key.is_unique and not set(a.key)&set(b.key)
    print('clean train:',len(a),a.label.sum(),a.post_id.nunique())
    print('lengths\n',pd.concat([x.length.describe() for x in [a,b]],axis=1))
    print('domain stats\n',pd.concat([x.groupby('domain').agg(n=('label','size'),pos=('label','sum'),posts=('post_id','nunique')) for x in [a,b]],axis=1))
    return a,b

def build(kind='word'):
    if kind=='char':
        v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=5,sublinear_tf=True)
    else:
        v=TfidfVectorizer(token_pattern=r'[a-z]+',ngram_range=(1,1 if kind=='uni' else 2),min_df=5,sublinear_tf=True)
    return make_pipeline(v,LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-7))

def scores(y,p):
    z=(p>=0.5).astype(int);tn,fp,fn,tp=map(int,confusion_matrix(y,z,labels=[0,1]).ravel())
    return dict(n=len(y),tn=tn,fp=fp,fn=fn,tp=tp,acc=(tn+tp)/len(y),pre=tp/max(tp+fp,1),rec=tp/max(tp+fn,1),
                f1=f1_score(y,z),macro=f1_score(y,z,average='macro'),auc=roc_auc_score(y,p),ap=average_precision_score(y,p))

def risks(y,p,keep):
    z=p>=.5
    er=(y!=z)
    return dict(n=len(y),kept=int(keep.sum()),defer=int((~keep).sum()),err=int(er.sum()),err_kept=int(er[keep].sum()),
                err_defer=int(er[~keep].sum()),risk=float(er.mean()),risk_kept=float(er[keep].mean()),
                risk_defer=float(er[~keep].mean()) if not keep.all() else None,coverage=float(keep.mean()),
                precision_when_flagged=float(y[z&keep].mean()) if np.any(z&keep) else None)
def boot(b,outs):
    """Paired nonparametric cluster bootstrap with the post as the resampling unit."""
    group=pd.factorize(b.post_id)[0]; n=group.max()+1
    y=b.label.to_numpy(); z=outs['word']>=.5;err=(z!=y);keep=outs['keep']
    cols=np.column_stack([np.ones(len(y)),err,keep,err&keep,(outs['char']>=.5)!=y, (outs['uni']>=.5)!=y, (outs['word']>=.5)&(y==1), ((outs['word']>=.5)|(y==1))])
    grouped=np.zeros((n,cols.shape[1]));np.add.at(grouped,group,cols)
    rng=np.random.default_rng(SEED)
    values=np.vstack([grouped[rng.integers(0,n,(250,n))].sum(axis=1) for i in range(40)])
    m,e,k,ek,ec,eu,tp,u=values.T
    tab=np.column_stack([e/m,ek/k,e/m-ek/k,k/m,(ec-e)/m,(eu-e)/m,2*tp/(tp+u), (e-ek)/e])
    return np.percentile(tab,[2.5,97.5],axis=0).T.tolist()

def main(datafile):
    print(platform.python_version(),sklearn.__version__,pd.__version__,np.__version__)
    a,b=readfiles(datafile)
    y=b.label.to_numpy()
    P={'majority':np.full(len(b),a.label.mean())}
    fit={}
    oof=np.zeros(len(a));folds=[]
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    for i,(tr,va) in enumerate(cv.split(a.text,a.label,a.post_id)):
        assert set(a.post_id[tr]).isdisjoint(a.post_id[va])
        m=build().fit(a.text[tr],a.label[tr])
        oof[va]=m.predict_proba(a.text[va])[:,1]
        folds.append(dict(fold=i+1,tr=len(tr),va=len(va),**scores(a.label.values[va],oof[va])))
    print('folds:',folds)
    conf=np.abs(oof-.5); tau=float(np.quantile(conf,.20))
    print('cv risks:',risks(a.label.values,oof,conf>=tau))
    print('tau:',tau)
    for kind in ['uni','word','char']:
        m=build(kind).fit(a.text,a.label);fit[kind]=m
        P[kind]=m.predict_proba(b.text)[:,1]
        print(kind,len(m[0].vocabulary_),m[1].n_iter_)
    p=P['word'];q=np.abs(p-.5);keep=q>=tau;err=(p>=.5)!=y
    out=dict(versions=[platform.python_version(),sklearn.__version__,pd.__version__,np.__version__],folds=folds,
             tau=tau,cv=risks(a.label.values,oof,conf>=tau),test={k:scores(y,v) for k,v in P.items()},
             full=risks(y,p,keep),kept=scores(y[keep],p[keep]),deferred=scores(y[~keep],p[~keep]),curve=[],domains={},agreement={},length={})
    out['boot']=boot(b,{**P,'keep':keep})
    for frac in [0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6]:
        t=float(np.quantile(conf,frac)) if frac>0 else 0
        out['curve'].append(dict(target=1-frac,tau=t,**risks(y,p,q>=t)))
    for dom in DOMAINS:
        idx=b.domain.eq(dom).values
        train=a[a.domain!=dom];other=build().fit(train.text,train.label).predict_proba(b.text[idx])[:,1]
        out['domains'][dom]=dict(**risks(y[idx],p[idx],keep[idx]),pos=int(y[idx].sum()),
                                  out_acc=scores(y[idx],other)['acc'],out_f1=scores(y[idx],other)['f1'],out_cov=float((abs(other-.5)>=tau).mean()))
    for label,idx in [('zero',b.confidence==0),('weak',(b.confidence>0)&(b.confidence<.8)),
                      ('high',(b.confidence>=.8)&(b.confidence<1)),('all',b.confidence==1)]:
        out['agreement'][label]=risks(y[idx],p[idx],keep[idx])
    for key,idx in [('short',b.length<65),('mid',b.length.between(65,101)),('long',b.length>101)]:
        out['length'][key]=risks(y[idx],p[idx],keep[idx])
    out['by_label']=[risks(y[y==k],p[y==k],keep[y==k]) for k in (0,1)]
    out['high_confidence_errors']=int((err & (q>=.3)).sum())
    # Descriptive upper decile only; it is not the selected cutoff.
    out['top10']=risks(y,p,q>=float(np.quantile(q,.9)))
    # Aggregate statistics only: no texts, post IDs or per-row labels in model artifacts.
    Path('results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,default=lambda v:v.item()),encoding='utf8')
    v,lr=fit['word']; features=v.get_feature_names_out()
    # Export coefficients for the local demo. Hash ngrams instead of distributing vocabulary or posts.
    weights={hashlib.sha256(s.encode('utf8')).hexdigest()[:20]:[float(idf),float(c)] for s,idf,c in zip(features,v.idf_,lr.coef_[0])}
    assert len(weights)==len(features)
    model={'w':weights,'b':float(lr.intercept_[0]),'tau':tau}
    Path('weights.json').write_text(json.dumps(model,separators=(',',':')),encoding='utf8')
    if Path('demo.tpl').exists():
        Path('demo.html').write_text(Path('demo.tpl').read_text(encoding='utf8').replace('__WEIGHTS__',json.dumps(model,separators=(',',':'))),encoding='utf8')
    print('model:',lr.intercept_[0])
    # Validation below: only newly composed demo examples, no quotations.
    if Path('examples.json').exists():
        for s in json.loads(Path('examples.json').read_text(encoding='utf8')):
            print('demo:',s[:23],fit['word'].predict_proba([s])[0,1])
    for key in ['test','full','kept','deferred','boot','domains','agreement','length','by_label','high_confidence_errors']:
        print(key,out[key])

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(Path(sys.argv[1] if len(sys.argv)>1 else 'dreaddit.zip'))
