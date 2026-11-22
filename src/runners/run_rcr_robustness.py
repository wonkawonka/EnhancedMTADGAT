"""Fixed, declared RCR robustness diagnostics; orchestration remains in notebook."""
import argparse,copy,io,json,hashlib,time,zipfile
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from src.models.rcr import RCRBackbone,condition_features,LinearResidualCalibration
from src.experiments.battery_data import Bundle,window_starts,write_json
from src.experiments.artifacts import Efficiency
from src.experiment_preflight import Preflight,sha256
from src.runners.run_battery_formal import seed_all,train_model,top_mean,object_scores,evaluate
from src.experiments.reference_models import fit_scale

class TrainView:
    """Virtual subset: every window stays within its original snippet."""
    def __init__(self,base,indices):
        self.base=base;self.indices=np.asarray(indices);self.lengths=dict(base.lengths)
        self.lengths['train']=base.lengths['train'][self.indices]
        self.offsets=np.r_[0,np.cumsum(self.lengths['train'])]
    def batch(self,part,positions,span,dtype=np.float32):
        if part!='train':return self.base.batch(part,positions,span,dtype)
        positions=np.asarray(positions);sid=np.searchsorted(self.offsets,positions,side='right')-1;local=positions-self.offsets[sid]
        assert np.all(local+span<=self.lengths['train'][sid])
        return self.base.batch(part,self.base.offsets['train'][self.indices[sid]]+local,span,dtype)

def moments(model,bundle,part,cfg,meter):
    pos,cnt=window_starts(bundle.lengths[part],cfg['span'],cfg['inference_stride']);q=np.empty((len(pos),8));m=np.empty((len(pos),2,7))
    with meter.phase('moments_'+part,windows=len(pos)),torch.no_grad():
        for lo in range(0,len(pos),cfg['batch']):
            x=torch.as_tensor(bundle.batch(part,pos[lo:lo+cfg['batch']],cfg['span']),device='cuda');r=(x-model(x)).cpu().numpy().astype('float64');hi=lo+len(x)
            assert np.isfinite(r).all();q[lo:hi]=condition_features(x,1,2).cpu().numpy();m[lo:hi,0]=r.mean(1);m[lo:hi,1]=r.var(1)
            if lo==0:np.testing.assert_allclose((r*r).mean(1),m[lo:hi,1]+m[lo:hi,0]**2,rtol=1e-10,atol=1e-20)
    return q,m,cnt,pos

def score(m,mu=0):return (m[:,1]+(m[:,0]-mu)**2).mean(1)
def ecdf(sorted_ref,s):return np.searchsorted(sorted_ref,s,side='right')/len(sorted_ref)

def ridge_fit(q,y,strength):
    qm=q.mean(0);qs=np.maximum(q.std(0),1e-8);z=(q-qm)/qs
    model=Ridge(alpha=len(q)*strength,fit_intercept=True,solver='cholesky').fit(z,y)
    return qm,qs,model.coef_.T,model.intercept_
def ridge_predict(par,q):qm,qs,w,b=par;return (q-qm)/qs@w+b

def ridge_cv(q,m,groups,plan,out):
    entities=np.array(sorted(set(groups)));rng=np.random.default_rng(plan['ridge']['split_seed']);rng.shuffle(entities);foldmap={v:i%3 for i,v in enumerate(entities)};fold=np.array([foldmap[x] for x in groups]);records=[]
    with threadpool_limits(2):
        for strength in plan['ridge']['strengths']:
            error=count=0
            for k in range(3):
                tr=fold!=k;va=~tr;par=ridge_fit(q[tr],m[tr,0],strength);err=np.square(ridge_predict(par,q[va])-m[va,0]);error+=err.sum();count+=err.size
            records.append({'strength':strength,'normal_cv_MSE':error/count})
        chosen=min(records,key=lambda x:x['normal_cv_MSE'])['strength'];par=ridge_fit(q,m[:,0],chosen)
    write_json(out/'ridge_cv.json',{'records':records,'chosen':chosen,'entity_folds':foldmap,'test_used':False});np.savez(out/'ridge.npz',q_mean=par[0],q_std=par[1],coef=par[2],intercept=par[3],strength=chosen)
    return par

def summarize_scores(scores,cnt,bundle,part,names,out):
    boundaries=np.r_[0,np.cumsum(cnt)];sn=np.array([[top_mean(scores[a:b,j]) for j in range(len(names))] for a,b in zip(boundaries[:-1],boundaries[1:])]);objs=[]
    for j in range(len(names)):v,y,ids=object_scores(sn[:,j],bundle.mapping[part],bundle.manifest['dataset']);objs.append(v)
    objs=np.array(objs).T
    np.savez_compressed(out/f'{part}_scores.npz',scores=objs,snippet_scores=sn,labels=y,object_ids=np.array(ids,dtype=str),sample_ids=np.array(bundle.mapping[part]['sample_ids'],dtype=str),entities=np.array(bundle.mapping[part]['entities'],dtype=str),names=np.array(names),native_scores=scores,boundaries=boundaries)
    return objs,y

def metrics(parts,names,out):
    rows={name:evaluate(parts['test'][0][:,i],parts['validation'][0][:,i],parts['test'][1]) for i,name in enumerate(names)};write_json(out/'metrics.json',rows);return rows

def smoke(device='cuda'):
    seed_all(3407);model=RCRBackbone(7).to(device);x=torch.randn(4,32,7,device=device)*.01;y=model(x);loss=torch.nn.functional.huber_loss(y,x);loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    r=(x-y).detach().cpu().numpy().astype('float64');m=np.stack([r.mean(1),r.var(1)],1);mu=np.ones((4,7))*.002
    np.testing.assert_allclose(score(m,mu),((r-mu[:,None,:])**2).mean((1,2)),rtol=1e-10)
    q=np.random.default_rng(1).normal(size=(100,8));target=q[:,:7]+.1;par=ridge_fit(q,target,.01);assert ridge_predict(par,q).shape==target.shape
    zz=(q-q.mean(0))/q.std(0);expected=np.linalg.solve(zz.T@zz+np.eye(8),zz.T@(target-target.mean(0)))
    np.testing.assert_allclose(par[2],expected,rtol=1e-10,atol=1e-12)
    assert np.array_equal(ecdf(np.array([1.,2.,2.]),np.array([0.,1.,2.,3.])),[0,1/3,1,1])
    return {'status':'passed','formula_and_gradients':'passed','torch':torch.__version__}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--bundle',type=Path);ap.add_argument('--payload',type=Path);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--dataset');ap.add_argument('--seed',type=int);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();p=json.loads(a.plan.read_text());a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    if a.smoke:write_json(a.output/'smoke.json',smoke());return
    ds=a.dataset;s=a.seed;key=f'{ds}_s{s}';case=next(c for c in p['cases'] if c['dataset']==ds and c['seed']==s);out=a.output/key;out.mkdir(exist_ok=True);gate=Preflight(out,a.plan,'ABC and D paired robustness');meter=Efficiency(out,torch.device('cuda'))
    gate.check('approved_plan',p['approved'],p['approval']);cfg=case['config'];assert cfg['seed']==s and cfg['dataset']==ds
    for file,h in p['source_hashes'].items():assert sha256(file)==h,file
    evidence=smoke();write_json(out/'smoke.json',evidence);gate.check('source_and_numeric',True,{'source_hashes':p['source_hashes'],'evidence':evidence})
    bundle=Bundle(a.bundle,ds,p['data'][ds]);gate.check('bundle',sha256(bundle.root/'bundle_manifest.json')==case['bundle_sha'],{'hash':case['bundle_sha'],'features':bundle.manifest['features']})
    checkpoint=a.payload/key/'selected.pt';gate.check('fixed_checkpoint',sha256(checkpoint)==case['checkpoint_sha'],{'sha256':case['checkpoint_sha']})
    cal=LinearResidualCalibration.load(a.payload/key/'calibration.npz');assert sha256(a.payload/key/'calibration.npz')==case['calibration_sha'];assert np.max(abs(cal.scale_high-.05))<1e-12
    write_json(out/'effective_config.json',case);write_json(out/'plan_snapshot.json',p)
    seed_all(s);model=RCRBackbone(7).cuda();model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True));model.eval();abc=out/'ABC';abc.mkdir(exist_ok=True)
    q,m,cnt,pos=moments(model,bundle,'train',cfg,meter);groups=np.repeat(np.array(bundle.mapping['train']['entities']),cnt);ridge=ridge_cv(q,m,groups,p,abc)
    refs=[np.sort(score(m)),np.sort(score(m,cal.parameters(q)[0]))];np.savez_compressed(abc/'normal_reference.npz',raw=refs[0],conditional=refs[1]);del q,m,groups
    names=['raw','global_mean','conditional_full','A_half','B_ridge','C_raw_cdf','C_cond_cdf','C_fused'];parts={};original={}
    for part in ['validation','test']:
        q,m,cnt,pos=moments(model,bundle,part,cfg,meter);mu=cal.parameters(q)[0];raw=score(m);cond=score(m,mu);cr=ecdf(refs[0],raw);cc=ecdf(refs[1],cond)
        scores=np.stack([raw,score(m,cal.mean_coef[-1]),cond,score(m,.5*mu),score(m,ridge_predict(ridge,q)),cr,cc,.5*(cr+cc)],1);parts[part]=summarize_scores(scores,cnt,bundle,part,names,abc)
        np.save(abc/f'{part}_window_starts.npy',pos)
        formal=np.load(a.payload/key/f'{part}_reference.npz');assert np.array_equal(formal['ids'],np.load(abc/f'{part}_scores.npz')['object_ids']);original[part]=formal
        rel=max(np.max(abs(parts[part][0][:,0]-formal['raw'])/np.maximum(formal['raw'],1e-30)),np.max(abs(parts[part][0][:,2]-formal['conditional'])/np.maximum(formal['conditional'],1e-30)))
        gate.check('reference_scores_'+part,rel<.005,{'max_relative_difference':float(rel)})
    for j,name in [(0,'raw'),(2,'conditional')]:
        disagree=int(np.sum((parts['test'][0][:,j]>=np.quantile(parts['validation'][0][:,j],.95))!=(original['test'][name]>=np.quantile(original['validation'][name],.95))))
        gate.check('reference_alarms_'+name,disagree==0,{'disagreements':disagree})
    metrics(parts,names,abc);print(key,'ABC COMPLETE',flush=True);del refs,q,m,scores,parts
    # D: same newly trained backbone for all three comparisons; full-pool scaler frozen.
    di=out/'D';di.mkdir(exist_ok=True);entities=np.array(bundle.mapping['train']['entities']);held=set(p['holdout_entities'][ds]);idx=np.flatnonzero(~np.isin(entities,list(held)));hi=np.flatnonzero(np.isin(entities,list(held)));assert len(idx)>0 and len(hi)>0
    train=TrainView(bundle,idx);hold=TrainView(bundle,hi);write_json(di/'split.json',{'weight_training_entities':sorted(set(entities[idx])),'calibration_entities':sorted(held),'weight_training_sample_ids':[bundle.mapping['train']['sample_ids'][i] for i in idx],'calibration_sample_ids':[bundle.mapping['train']['sample_ids'][i] for i in hi],'scaler':'original full normal-training pool scaler retained; holdout excluded from weight gradients, not scaler fitting'})
    # Validate virtual indexing against original windows before training.
    positions,_=window_starts(train.lengths['train'],cfg['span'],cfg['train_stride']);probe=positions[[0,len(positions)//2,-1]];v=train.batch('train',probe,cfg['span']);assert np.isfinite(v).all()
    for j,position in enumerate(probe):
        sid=np.searchsorted(train.offsets,position,side='right')-1
        expected=bundle.batch('train',np.array([bundle.offsets['train'][idx[sid]]+position-train.offsets[sid]]),cfg['span'])[0]
        np.testing.assert_array_equal(v[j],expected)
    gate.check('D_entity_isolation_and_view',set(entities[idx]).isdisjoint(held),{'train_entities':len(set(entities[idx])),'holdout_entities':len(held),'train_snippets':len(idx),'holdout_snippets':len(hi)})
    seed_all(s);model=RCRBackbone(7).cuda();seed_all(s);identity={'plan':sha256(a.plan),'case':case,'holdout_entities':sorted(held)}
    ready,_=train_model(model,'rcr',cfg,p['training_policy'],train,di,torch.device('cuda'),meter,gate,identity,0);assert ready
    qi,mi,_,_=moments(model,train,'train',cfg,meter);qh,mh,_,_=moments(model,hold,'train',cfg,meter)
    with threadpool_limits(2):ci=fit_scale(qi,mi,.05);ch=fit_scale(qh,mh,.05)
    ci.save(di/'calibration_in.npz');ch.save(di/'calibration_holdout.npz');del qi,mi,qh,mh
    dn=['D_raw','D_in_sample','D_holdout'];parts={}
    for part in ['validation','test']:
        q,m,cnt,pos=moments(model,bundle,part,cfg,meter);scores=np.stack([score(m),score(m,ci.parameters(q)[0]),score(m,ch.parameters(q)[0])],1);parts[part]=summarize_scores(scores,cnt,bundle,part,dn,di);np.save(di/f'{part}_window_starts.npy',pos)
    metrics(parts,dn,di);meter.close();gate.require(['approved_plan','source_and_numeric','bundle','fixed_checkpoint','reference_scores_validation','reference_scores_test','reference_alarms_raw','reference_alarms_conditional','D_entity_isolation_and_view','first_batch_main'])
    write_json(out/'complete.json',{'status':'complete','case':key,'score_cells':11,'fresh_trainings':1,'plan_sha':sha256(a.plan),'files':{str(f.relative_to(out)):sha256(f) for f in out.rglob('*') if f.is_file()}})
    archive=a.output/(key+'.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file():z.write(f,str(f.relative_to(out)))
    print(key,'ALL COMPLETE',archive.stat().st_size,flush=True)
if __name__=='__main__':main()
