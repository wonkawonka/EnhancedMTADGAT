"""Frozen-score exploratory conditional threshold diagnostic; no backbone training."""
import io,json,hashlib,time,zipfile,sys,warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,mean_pinball_loss
from threadpoolctl import threadpool_limits
from src.models.rcr import condition_features
from src.experiments.battery_data import starts,write_json

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()

def fit(x,y,p):
 sc=StandardScaler().fit(x);scale=max(float(np.quantile(y,p['quantile'])),np.finfo(float).tiny)
 m=QuantileRegressor(quantile=p['quantile'],alpha=p['alpha'],solver='highs').fit(sc.transform(x),y/scale)
 return sc,m,scale

def predict(model,x):
 sc,m,scale=model
 return np.maximum(m.predict(sc.transform(x))*scale,max(scale*1e-6,np.finfo(float).tiny))

def metrics(s,y,t):
 assert np.isfinite(s).all() and np.isfinite(t).all() and np.all(t>0)
 alarm=s>=t;r=s/t
 return dict(AP=average_precision_score(y,r),AUROC=roc_auc_score(y,r),Precision=precision_score(y,alarm,zero_division=0),Recall=recall_score(y,alarm,zero_division=0),F1=f1_score(y,alarm,zero_division=0),FPR=float(alarm[y==0].mean()))

def features(root,ds,part,p,mapping):
 raw=np.load(root/f'{part}_raw.npy',mmap_mode='r');lengths=np.load(root/f'{part}_lengths.npy');sc=np.load(root/'scaler.npz');width=sc['maximum']-sc['minimum'];width=np.where(width<1e-12,1,width)
 span,stride=p['windows'][ds];offset=0;qs=[]
 for n in lengths:
  loc=starts(int(n),span,stride);total=np.zeros(8)
  for lo in range(0,len(loc),512):
   pos=offset+loc[lo:lo+512];x=((raw[pos[:,None]+np.arange(span)].astype(float)-sc['minimum'])/width).astype('float32');q=condition_features(torch.from_numpy(x),1,2).numpy();total+=q.astype(float).sum(0)
  qs.append(total/len(loc));offset+=int(n)
 q=np.array(qs);entities=np.array(mapping['entities'],dtype=str)
 if ds=='Brand1':
  ids=list(dict.fromkeys(entities));q=np.array([q[entities==e].mean(0) for e in ids]);groups=np.array(ids)
 else:ids=mapping['sample_ids'];groups=entities
 assert np.isfinite(q).all()
 return q,np.array(ids,dtype=str),groups

def main():
 started=time.time();torch.set_num_threads(2);path=Path(sys.argv[1]);p=json.loads(path.read_text());out=Path(p['output']);out.mkdir(parents=True,exist_ok=True);assert not (out/'complete.json').exists(),'Completed output must not be overwritten'
 write_json(out/'plan_snapshot.json',p);pre={'plan_sha':sha(path),'runner_sha':sha(__file__),'device':'CPU','precision':'float64 fitting / original float32 condition features','initialization':'fixed prior scores; no backbone training','checks':{}}
 def check(k,ok):
  pre['checks'][k]='passed' if ok else 'failed';write_json(out/'preflight.json',pre);assert ok,k
 for f,h in p['source_hashes'].items():check('source_'+f,sha(f)==h)
 # Formula check: scalar threshold preserves ordering; thresholds must stay positive.
 xx=np.arange(20.).reshape(10,2);yy=np.linspace(.1,1,10);fm=fit(xx,yy,p);check('fit_numeric',np.isfinite(predict(fm,xx)).all());check('pinball_formula',np.isclose(mean_pinball_loss([0,2],[1,1],alpha=.95),.5))
 receipts=json.loads(Path(p['receipts']).read_text());cases={}
 for rec in receipts:
  for c in rec['completed']:cases[c['dataset'],c['seed']]=(Path(rec['directory'])/'artifacts'/c['archive'],c['sha256'])
 rows=[];binrows=[];bootrows=[]
 for ds in p['datasets']:
  root=Path(p['input_root'])/ds;check(ds+'_manifest',sha(root/'bundle_manifest.json')==p['bundle_manifests'][ds]);manifest=json.loads((root/'bundle_manifest.json').read_text());mapping=json.loads((root/'mapping.json').read_text())
  for name,h in manifest['files'].items():check(ds+'_file_'+name,sha(root/name)==h)
  entitysets=[set(mapping[k]['entities']) for k in ['train','validation','test']];check(ds+'_isolation',all(entitysets[i].isdisjoint(entitysets[j]) for i,j in [(0,1),(0,2),(1,2)]));check(ds+'_normal_validation',not any(mapping['validation']['labels']))
  data={part:features(root,ds,part,p,mapping[part]) for part in ['validation','test']};x,vid,vg=data['validation'];xt,tid,tg=data['test'];groups=np.array(sorted(set(vg)));np.random.default_rng(p['cv_seed']).shuffle(groups);foldmap={g:i%p['cv_folds'] for i,g in enumerate(groups)};fold=np.array([foldmap[g] for g in vg]);check(ds+'_folds',len(groups)>=p['cv_folds']*2)
  dsout=out/ds;dsout.mkdir(exist_ok=True);np.savez_compressed(dsout/'conditions.npz',validation=x,test=xt,validation_ids=vid,test_ids=tid);edges={j:np.quantile(x[:,j],[1/3,2/3]) for j in [0,4]};print('FEATURES',ds,len(x),'objects',len(groups),'validation entities',flush=True)
  for seed in p['seeds']:
   arc,h=cases[ds,seed];check(f'{ds}_{seed}_archive',sha(arc)==h)
   with zipfile.ZipFile(arc) as z:
    va=np.load(io.BytesIO(z.read('ABC/validation_scores.npz')));te=np.load(io.BytesIO(z.read('ABC/test_scores.npz')));check(f'{ds}_{seed}_alignment',np.array_equal(va['object_ids'],vid) and np.array_equal(te['object_ids'],tid) and va['names'][0]=='raw' and te['names'][0]=='raw');y=va['scores'][:,0];s=te['scores'][:,0];labels=te['labels'];check(f'{ds}_{seed}_normal_scores',np.all(va['labels']==0) and np.isfinite(y).all() and np.all(y>=0))
   cv=[];oof0=np.zeros(len(y));oof1=np.zeros(len(y))
   for k in range(p['cv_folds']):
    tr=fold!=k;vl=~tr;model=fit(x[tr],y[tr],p);oof0[vl]=np.quantile(y[tr],p['quantile']);oof1[vl]=predict(model,x[vl])
   for lam in p['lambdas']:cv.append({'lambda':lam,'normal_oof_pinball':mean_pinball_loss(y,(1-lam)*oof0+lam*oof1,alpha=p['quantile'])})
   lam=min(cv,key=lambda r:(r['normal_oof_pinball'],r['lambda']))['lambda'];model=fit(x,y,p);glob=float(np.quantile(y,p['quantile']));t0=np.full(len(s),glob);t1=predict(model,xt);ts=[t0,t1,(1-lam)*t0+lam*t1];cell=dsout/f'seed{seed}';cell.mkdir(exist_ok=True)
   write_json(cell/'selection.json',{'cv':cv,'chosen_lambda':lam,'foldmap':foldmap,'test_used_for_selection':False,'global_threshold':glob,'coef':model[1].coef_.tolist(),'intercept':float(model[1].intercept_),'x_mean':model[0].mean_.tolist(),'x_scale':model[0].scale_.tolist(),'y_scale':model[2],'validation_entities':len(groups)})
   for method,t in zip(p['methods'],ts):
    met=metrics(s,labels,t);alarm=s>=t;base=s>=t0;rows.append(dict(dataset=ds,seed=seed,method=method,chosen_lambda=lam if method=='T2' else '',new_fault=int(np.sum(alarm&~base&(labels==1))),lost_fault=int(np.sum(~alarm&base&(labels==1))),**met))
    for j,ed in edges.items():
     bins=np.searchsorted(ed,xt[:,j],side='right')
     for b in range(3):
      ix=bins==b;n0=int(np.sum(ix&(labels==0)));n1=int(np.sum(ix&(labels==1)));binrows.append(dict(dataset=ds,seed=seed,method=method,condition=['current','soc'][j==4],bin=b,normal=n0,fault=n1,FPR=float(alarm[ix&(labels==0)].mean()) if n0 else None,Recall=float(alarm[ix&(labels==1)].mean()) if n1 else None))
   np.savez_compressed(cell/'scores.npz',raw=s,thresholds=np.array(ts),labels=labels,object_ids=tid,entities=tg,methods=p['methods'],validation_raw=y,validation_ids=vid,fold=fold,oof_global=oof0,oof_conditional=oof1)
   # Paired entity bootstrap: same resampled entities for each method.
   unique=np.unique(tg);idxs=[np.flatnonzero(tg==e) for e in unique];rng=np.random.default_rng(p['bootstrap_seed']);diff={m:[] for m in ['T1','T2']}
   for b in range(p['bootstrap']):
    ix=np.concatenate([idxs[i] for i in rng.integers(len(unique),size=len(unique))]);yy=labels[ix]
    if len(np.unique(yy))<2:continue
    bm=metrics(s[ix],yy,ts[0][ix])
    for j,m in enumerate(['T1','T2'],1):
     mm=metrics(s[ix],yy,ts[j][ix]);diff[m].append([mm[k]-bm[k] for k in ['Recall','FPR','F1','AUROC']])
   for m,v in diff.items():
    for j,k in enumerate(['Recall','FPR','F1','AUROC']):
     low,high=np.quantile(np.array(v)[:,j],[.025,.975]);bootrows.append(dict(dataset=ds,seed=seed,method=m,metric=k,delta_low=low,delta_high=high,valid_replicates=len(v)))
   pd.DataFrame(rows).to_csv(out/'results.csv',index=False);print('DONE',ds,seed,'lambda',lam,flush=True)
 pd.DataFrame(binrows).to_csv(out/'condition_bins.csv',index=False);pd.DataFrame(bootrows).to_csv(out/'paired_bootstrap.csv',index=False);f=pd.DataFrame(rows);f.groupby(['method','dataset'])[['AP','AUROC','Precision','Recall','F1','FPR']].agg(['mean','std']).to_csv(out/'summary.csv');check('27_cells',len(rows)==p['expected']);write_json(out/'complete.json',{'status':'complete','cells':len(rows),'wall_seconds':time.time()-started,'plan_sha':sha(path),'runner_sha':sha(__file__)});print(f.groupby(['method','dataset'])[['AP','AUROC','F1','FPR']].mean().round(4).to_string(),flush=True)

if __name__=='__main__':
 with threadpool_limits(2):main()
