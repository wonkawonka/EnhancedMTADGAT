"""Local full-data exploratory probes. Does not modify the formal experiment runner."""
import argparse,json,time,hashlib,io,zipfile
from pathlib import Path
import numpy as np
import torch
from src.models.rcr import RCRBackbone
from src.models.rcr_mechanism_probe import ConditionalReconstruction,corrupt,loo_predict
from src.experiments.battery_data import Bundle,window_starts,write_json
from src.experiment_preflight import sha256
from src.runners.run_battery_formal import seed_all,top_mean,object_scores,evaluate

RESP=[0,3,4,5,6]
def make(kind):
 return ConditionalReconstruction(enabled=kind=='conditional') if kind in ['conditional','constant'] else RCRBackbone(7)
def pred(m,x,kind,training=False):
 if kind=='loo':return loo_predict(m,x)
 return m(corrupt(x,kind) if training and kind in ['time','variable'] else x)
def loss(m,x,kind,training=False):
 target=RESP if kind in ['conditional','constant'] else list(range(7))
 return torch.nn.functional.huber_loss(pred(m,x,kind,training)[...,target],x[...,target])
def smoke(out):
 seed_all(3407);torch.set_num_threads(2);x=torch.randn(2,32,7,device='cuda');checks={}
 for kind in ['time','variable','constant','conditional','loo']:
  m=make(kind).cuda();v=loss(m,x,kind,True);v.backward();assert torch.isfinite(v) and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
  if kind=='loo':
   m.eval()
   with torch.no_grad():
    a=pred(m,x,kind)
    for j in range(7):
     z=x.clone();z[:,:,j]+=10;torch.testing.assert_close(pred(m,z,kind)[:,:,j],a[:,:,j],rtol=0,atol=0)
  checks[kind]='passed'
 write_json(out,{'checks':checks,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'scope':'finite loss and gradients; LOO exact target perturbation invariance; not full epoch timing'})

def score(m,b,c,kind,part,out):
 positions,cnt=window_starts(b.lengths[part],c['span'],c['inference_stride']);vals=[];m.eval();target=RESP if kind in ['conditional','constant'] else list(range(7))
 with torch.no_grad():
  for lo in range(0,len(positions),c['batch']):
   x=torch.as_tensor(b.batch(part,positions[lo:lo+c['batch']],c['span']),device='cuda');v=(pred(m,x,kind)[...,target]-x[...,target]).double().square().mean((1,2));assert torch.isfinite(v).all();vals.append(v.cpu().numpy())
 native=np.concatenate(vals);bounds=np.r_[0,np.cumsum(cnt)];sn=np.array([top_mean(native[a:z]) for a,z in zip(bounds[:-1],bounds[1:])]);s,y,ids=object_scores(sn,b.mapping[part],b.manifest['dataset']);np.savez_compressed(out/f'{part}_scores.npz',scores=s,labels=y,object_ids=np.array(ids,dtype=str),sample_ids=b.mapping[part]['sample_ids'],native_scores=native,boundaries=bounds)
 return s,y

def main(plan, args):
 p=json.loads(Path(plan).read_text());
 if args.dataset:p['datasets']=[args.dataset]
 if args.seed is not None:p['seeds']=[args.seed]
 if args.variant:p['variants']=[args.variant]
 if args.bundle:p['input_root']=args.bundle
 if args.output:p['output']=args.output
 root=Path(p['output']);root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);assert p['approved']
 for f,h in p['source_hashes'].items():assert sha256(f)==h,f
 smoke(root/'cuda_smoke.json');write_json(root/'plan_snapshot.json',p)
 for ds in p['datasets']:
  case=next(c for c in p['cases'] if c['dataset']==ds);b=Bundle(p['input_root'],ds,p['data'][ds]);assert sha256(b.root/'bundle_manifest.json')==case['bundle_sha']
  for seed in p['seeds']:
   c=next(v['config'] for v in p['cases'] if v['dataset']==ds and v['seed']==seed)
   for kind in p['variants']:
    out=root/ds/f'{kind}_s{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():continue
    identity={'plan_sha':sha256(plan),'source_hashes':p['source_hashes'],'dataset':ds,'seed':seed,'kind':kind,'config':c}
    seed_all(seed);m=make(kind).cuda();opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);train,_=window_starts(b.lengths['train'],c['span'],c['train_stride']);val,_=window_starts(b.lengths['validation'],c['span'],c['validation_stride']);best=float('inf');bad=0;history=[];begin=time.time();start_epoch=1;torch.cuda.reset_peak_memory_stats()
    if (out/'latest.pt').exists():
     ck=torch.load(out/'latest.pt',weights_only=False);assert ck['identity']==identity;m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);best=ck['best'];bad=ck['bad'];history=ck['history'];start_epoch=ck['epoch']+1;torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    write_json(out/'preflight.json',{'identity':identity,'checks':{'bundle_and_scaler':'passed','source_hashes':'passed','cuda_smoke':'passed','full_windows':'passed','first_batch':'not_checked'},'train_windows':len(train),'validation_windows':len(val),'initialization':'from scratch or identity-bound epoch resume','device':torch.cuda.get_device_name(),'precision':'float32','target_channels':RESP if kind in ['conditional','constant'] else list(range(7))})
    for epoch in range(start_epoch,c['formal_epochs']+1):
     t=time.time();m.train();order=np.random.default_rng(seed+epoch-1).permutation(train);total=0;seen=0;last=time.time()
     for lo in range(0,len(order),c['batch']):
      x=torch.as_tensor(b.batch('train',order[lo:lo+c['batch']],c['span']),device='cuda');opt.zero_grad(set_to_none=True);v=loss(m,x,kind,True);assert torch.isfinite(v);v.backward();grads=[q.grad for q in m.parameters() if q.grad is not None];assert grads and all(torch.isfinite(g).all() for g in grads);opt.step();total+=v.item()*len(x);seen+=len(x)
      if lo==0:
       gate=json.loads((out/'preflight.json').read_text());gate['checks']['first_batch']='passed';gate['first_loss']=v.item();write_json(out/'preflight.json',gate)
      if time.time()-last>30:write_json(out/'progress.json',{'epoch':epoch,'windows':seen,'total_windows':len(train),'train_loss':total/seen});last=time.time()
     m.eval();vs=0;vn=0
     with torch.no_grad():
      for lo in range(0,len(val),c['batch']):
       x=torch.as_tensor(b.batch('validation',val[lo:lo+c['batch']],c['span']),device='cuda');v=loss(m,x,kind);assert torch.isfinite(v);vs+=v.item()*len(x);vn+=len(x)
     vl=vs/vn
     if vl<best:best=vl;bad=0;torch.save(m.state_dict(),out/'best.pt');selected=epoch
     else:bad+=1
     history.append({'epoch':epoch,'train':total/seen,'validation':vl,'seconds':time.time()-t});write_json(out/'history.json',history)
     torch.save({'identity':identity,'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},out/'latest.tmp');(out/'latest.tmp').replace(out/'latest.pt')
     print(json.dumps({'dataset':ds,'seed':seed,'kind':kind,**history[-1]}),flush=True)
     if bad>=p['patience']:break
    m.load_state_dict(torch.load(out/'best.pt',weights_only=True));v,_=score(m,b,c,kind,'validation',out);s,y=score(m,b,c,kind,'test',out);write_json(out/'metrics.json',evaluate(s,v,y))
    if kind=='loo':
     if args.reference:
      vv=np.load(Path(args.reference)/f'{ds}_s{seed}'/'validation_reference.npz');tt=np.load(Path(args.reference)/f'{ds}_s{seed}'/'test_reference.npz');sv=vv['raw'];st=tt['raw'];vi=vv['ids'];ti=tt['ids']
     else:
      rec=json.loads(Path(p['receipts']).read_text());r=next(r for r in rec if any(a['dataset']==ds and a['seed']==seed for a in r['completed']));a=next(a for a in r['completed'] if a['dataset']==ds and a['seed']==seed);arc=Path(r['directory'])/'artifacts'/a['archive'];assert sha256(arc)==a['sha256']
      with zipfile.ZipFile(arc) as z:
       vv=np.load(io.BytesIO(z.read('ABC/validation_scores.npz')));tt=np.load(io.BytesIO(z.read('ABC/test_scores.npz')));sv=vv['scores'][:,0];st=tt['scores'][:,0];vi=vv['object_ids'];ti=tt['object_ids']
     assert np.array_equal(np.load(out/'test_scores.npz')['object_ids'],ti);assert np.array_equal(np.load(out/'validation_scores.npz')['object_ids'],vi);vr=np.quantile(v,.95);sr=np.quantile(sv,.95);assert vr>0 and sr>0;fv=.5*(v/vr+sv/sr);ft=.5*(s/vr+st/sr);write_json(out/'fusion_metrics.json',evaluate(ft,fv,y));np.savez_compressed(out/'fusion_scores.npz',validation=fv,test=ft,labels=y,object_ids=ti)
    write_json(out/'complete.json',{'status':'complete','selected_epoch':min(history,key=lambda h:h['validation'])['epoch'],'wall_seconds_this_invocation':time.time()-begin,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'parameters':sum(q.numel() for q in m.parameters()),'identity':identity});del m,opt;torch.cuda.empty_cache()
 write_json(root/'complete.json',{'status':'complete','trained_cells':len(p['datasets'])*len(p['seeds'])*len(p['variants'])})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('plan');a.add_argument('--smoke-only',action='store_true');a.add_argument('--dataset');a.add_argument('--seed',type=int);a.add_argument('--variant');a.add_argument('--bundle');a.add_argument('--output');a.add_argument('--reference');args=a.parse_args()
 if args.smoke_only:smoke(Path(json.loads(Path(args.plan).read_text())['output'])/'cuda_smoke.json')
 else:main(args.plan,args)
