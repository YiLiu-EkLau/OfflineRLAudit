"""One resumable full RDT or RIQL job from the prepared experiment queue."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from common import (load_official,freeze,write_json,npz,seed_all,rng_state,restore_rng,
                    save_checkpoint,build_sequences,evaluator_metrics,evaluate_rdt,evaluate_riql)


def mean_or_none(values,mask):
    return float(np.mean(values[mask])) if np.any(mask) else None


def rdt_audit(api,model,dataset,initial,truth,config,folder,step):
    import torch
    n=len(initial['actions'])
    attenuation=np.full(n,np.nan,np.float32)
    prediction_error_initial=np.full(n,np.nan,np.float32)
    current_actions=np.concatenate([x['actions'] for x in dataset.dataset])
    initial_error=np.mean((initial['actions']-truth['clean_actions'])**2,axis=1)
    remaining_error=np.mean((current_actions-truth['clean_actions'])**2,axis=1)
    windows=[]
    for traj,length in enumerate(dataset.lengths):
        for start in range(0,int(length),config.seq_len):
            windows.append((traj,start))
    model.eval()
    with torch.no_grad():
        for begin in range(0,len(windows),128):
            batch_windows=windows[begin:begin+128]
            columns=list(zip(*[dataset._SequenceDataset__prepare_sample(i,start) for i,start in batch_windows]))
            batch=[torch.as_tensor(np.stack(v),device=config.device) for v in columns]
            states,actions,returns,rewards,times,mask,attack,trajectories=batch
            pred,_=model(states,actions,returns,times,padding_mask=~mask.bool())
            mse=(pred-actions).square().mean(-1)
            phi=1.-torch.exp(-config.wmse_coef[0]*mse)
            for row,(traj,start) in enumerate(batch_windows):
                valid=min(config.seq_len,int(dataset.lengths[traj])-start)
                ix=np.arange(dataset.global_starts[traj]+start,dataset.global_starts[traj]+start+valid)
                attenuation[ix]=phi[row,:valid].cpu().numpy()
                prediction_error_initial[ix]=np.mean((pred[row,:valid].cpu().numpy()-initial['actions'][ix])**2,axis=1)
    if not np.isfinite(attenuation).all():
        raise RuntimeError('RDT audit missed tokens')
    model.train()
    corrupt=truth['is_corrupt'].astype(bool)
    rec=truth['is_rare'].astype(bool)
    dec=truth['is_dense'].astype(bool)&corrupt
    changed=np.any(np.abs(current_actions-initial['actions'])>1e-7,axis=1)
    report=dict(step=step,actual_current_target_attenuation=evaluator_metrics(attenuation,truth),
        overall_initial_action_MSE=float(initial_error.mean()),overall_remaining_action_MSE=float(remaining_error.mean()),
        corrupt_initial_action_MSE=mean_or_none(initial_error,corrupt),
        corrupt_remaining_action_MSE=mean_or_none(remaining_error,corrupt),
        DEC_initial_action_MSE=mean_or_none(initial_error,dec),DEC_remaining_action_MSE=mean_or_none(remaining_error,dec),
        REC_remaining_action_MSE=mean_or_none(remaining_error,rec),
        REC_modified_fraction=mean_or_none(changed,rec),
        corrupt_improved_fraction=mean_or_none(remaining_error<initial_error-1e-10,corrupt),
        corrupt_worsened_fraction=mean_or_none(remaining_error>initial_error+1e-10,corrupt),
        corrupt_error_halved_fraction=mean_or_none(remaining_error<=.5*initial_error,corrupt),
        DEC_weighted_remaining_MSE=mean_or_none((1.-attenuation)*remaining_error,dec),
        unique_modified_tokens=int(changed.sum()),
        semantics='Suppression uses current repaired targets. Remaining corruption is measured against clean actions, using the original DEC groups.')
    npz(folder/f'audit_s{step}.npz',action_attenuation=attenuation,
        action_MSE_to_initial_target=prediction_error_initial,initial_action_error=initial_error,
        remaining_action_error=remaining_error,actions_after_repair=current_actions)
    return report


def train_rdt(api,job,observed,truth,protocol,env,folder,args):
    import torch
    cfg=SimpleNamespace(state_dim=observed['observations'].shape[1],action_dim=observed['actions'].shape[1],
        seq_len=20,episode_len=1000,embedding_dim=128,num_layers=3,num_heads=1,
        attention_dropout=0.,residual_dropout=.1,embedding_dropout=.2,mlp_embedding=False,
        mlp_head=False,mlp_reward=True,embed_order='rsa',device=args.device,
        loss_fn='wmse',wmse_coef=(1.,1.),reward_coef=1.,debug=False,
        correct_thershold=(6.,0.),reward_scale=.001,recalculate_return=False,action_range=[-1.+1e-6,1.-1e-6])
    steps=args.smoke_steps if args.smoke else protocol['rdt']['updates']
    repair_after=1 if args.smoke else protocol['rdt']['repair_start_after']
    eval_steps=[steps] if args.smoke else protocol['rdt']['evaluation_steps']
    primary=[steps] if args.smoke else protocol['rdt']['primary_steps']
    audit_steps=sorted(set([steps] if args.smoke else [50000,80000,100000]))
    dataset=build_sequences(api,observed,truth,cfg)
    model=api.set_model(cfg)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4,betas=(.9,.999))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/10000.,1.))
    distributions=[api.RunningMeanStd(thershold=6.),None]
    evaluations=[];audits=[];losses=[];start=0;correction_events=0
    checkpoint=folder/'latest.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=args.device,weights_only=False)
        if saved['total_steps']!=steps: raise ValueError('Resume step budget differs')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);dataset.dataset=saved['dataset']
        distributions[0].__dict__.update(saved['action_running_stats'])
        start=saved['step'];evaluations=saved['evaluations'];audits=saved['audits'];losses=saved['losses']
        correction_events=saved['correction_events'];restore_rng(saved['rng'])
    tick=time.monotonic()
    for step in range(start+1,steps+1):
        batch=dataset.get_batch(64)
        optimizer.zero_grad(set_to_none=True)
        loss,logs,_,info=api.compute_loss(cfg,model,batch)
        if not torch.isfinite(loss): raise FloatingPointError('RDT loss is nonfinite')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.25)
        optimizer.step();scheduler.step()
        correct=job['algorithm']=='rdt_repair_on' and step>repair_after
        fixes,_=api.correct_outliers(cfg,info,distributions,correct=correct)
        if correct:
            for name,fix in fixes.items():
                if name!='actions': raise RuntimeError('Action-only protocol attempted reward repair')
                dataset.correct(fix['traj_indexs'],fix['time_steps'],fix['correct_data'],name)
                correction_events+=sum(int(t)<len(dataset.dataset[int(i)]['actions'])
                    for i,t in zip(fix['traj_indexs'],fix['time_steps']))
        if step%1000==0 or step==steps:
            losses.append(dict(step=step,**logs))
            write_json(folder/'progress.json',dict(step=step,total_steps=steps,correction_events=correction_events,
                elapsed_seconds_this_process=time.monotonic()-tick,loss=float(loss.detach().cpu())))
            print(job['run_id'],'STEP',step,'corrections',correction_events,flush=True)
        if step in audit_steps:
            audits.append(rdt_audit(api,model,dataset,observed,truth,cfg,folder,step))
        if step in eval_steps and not args.skip_eval:
            value=evaluate_rdt(env,model,dataset,protocol['rdt']['target_return'][job['task']],
                1 if args.smoke else 10,job['seed']+10000,args.device)
            evaluations.append(dict(step=step,**value));write_json(folder/'evaluations.json',evaluations)
        if step%5000==0 or step in eval_steps or step==steps:
            save_checkpoint(checkpoint,dict(step=step,total_steps=steps,model=model.state_dict(),
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),dataset=dataset.dataset,
                action_running_stats=distributions[0].__dict__,rng=rng_state(),
                evaluations=evaluations,audits=audits,losses=losses,correction_events=correction_events))
    values=[x['normalized_score'] for x in evaluations if x['step'] in primary]
    if not args.skip_eval and len(values)!=len(primary): raise RuntimeError('Missing primary evaluation checkpoints')
    return dict(job=job,updates=steps,primary_score=float(np.mean(values)) if values else None,
        primary_steps=primary,evaluations=evaluations,audits=audits,losses=losses,
        correction_events=correction_events,completed=True,reportable=not args.smoke)


def riql_audit(trainer,tensors,truth,sigma,folder,step):
    import torch
    n=len(tensors[0]);phi=np.zeros(n,np.float32);actor_weights=np.zeros(n,np.float32)
    abs_td=np.zeros(n,np.float32);q_std=np.zeros(n,np.float32)
    with torch.no_grad():
        for begin in range(0,n,8192):
            sl=slice(begin,min(begin+8192,n));states,actions,rewards,nextstates,dones=[v[sl] for v in tensors]
            target=(rewards.squeeze(-1)+(1.-dones.squeeze(-1))*.99*trainer.vf(nextstates)).clamp(-100.,1000.)
            delta=(target.unsqueeze(0)-trainer.qf(states,actions)).abs()
            beta_huber=1./sigma**2
            attenuation=1.-torch.minimum(torch.ones_like(delta),beta_huber/delta.clamp(min=1e-12))
            phi[sl]=attenuation.mean(0).cpu().numpy();abs_td[sl]=delta.mean(0).cpu().numpy()
            ensemble=trainer.q_target(states,actions)
            adv=torch.quantile(ensemble,trainer.quantile,dim=0)-trainer.vf(states)
            actor_weights[sl]=torch.exp(3.*adv).clamp(max=100.).cpu().numpy()
            q_std[sl]=ensemble.std(0).cpu().numpy()
    rec=truth['is_rare'].astype(bool);dec=truth['is_dense'].astype(bool)&truth['is_corrupt'].astype(bool)
    npz(folder/f'audit_s{step}.npz',huber_relative_attenuation=phi,actor_advantage_weight=actor_weights,
        absolute_clamped_TD=abs_td,q_ensemble_std=q_std)
    return dict(step=step,huber_relative_attenuation=evaluator_metrics(phi,truth),
        actor_weight_REC=mean_or_none(actor_weights,rec),actor_weight_DEC=mean_or_none(actor_weights,dec),
        TD_REC=mean_or_none(abs_td,rec),TD_DEC=mean_or_none(abs_td,dec),
        semantics='Critic suppression is relative Huber attenuation against a quadratic-gradient baseline. Actor advantage weights and Q spread describe the policy and critic responses.')


def train_riql(api,job,observed,truth,protocol,env,folder,args):
    import torch
    keep=observed['timeouts']<.5
    data={k:v[keep] for k,v in observed.items()}
    truth={k:v[keep] for k,v in truth.items()}
    states=data['observations'];nextstates=data['next_observations']
    both=np.concatenate([states,nextstates],0)
    mean=both.mean(0);std=both.std(0)+1e-3
    arrays=[(states-mean)/std,data['actions'],data['rewards'][:,None],
            (nextstates-mean)/std,data['terminals'][:,None]]
    tensors=[torch.as_tensor(x,dtype=torch.float32,device=args.device) for x in arrays]
    n=len(states);sd=states.shape[1];ad=data['actions'].shape[1]
    q=api.VectorizedQ(sd,ad,num_critics=5).to(args.device)
    v=api.ValueFunction(sd).to(args.device)
    actor=api.DeterministicPolicy(sd,ad,1.).to(args.device)
    qopt=torch.optim.Adam(q.parameters(),lr=3e-4)
    vopt=torch.optim.Adam(v.parameters(),lr=3e-4)
    aopt=torch.optim.Adam(actor.parameters(),lr=3e-4)
    steps=args.smoke_steps if args.smoke else protocol['riql']['updates']
    eval_steps=[steps] if args.smoke else protocol['riql']['evaluation_steps']
    primary=[steps] if args.smoke else protocol['riql']['primary_steps']
    sigma=protocol['riql']['sigma'][job['task']]
    trainer=api.ImplicitQLearning(max_action=1.,actor=actor,actor_optimizer=aopt,q_network=q,q_optimizer=qopt,
        v_network=v,v_optimizer=vopt,max_steps=steps,sigma=sigma,
        quantile=protocol['riql']['quantile'][job['task']],device=args.device)
    checkpoint=folder/'latest.pt';start=0;evaluations=[];audits=[];losses=[]
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=args.device,weights_only=False)
        if saved['total_steps']!=steps: raise ValueError('Resume step budget differs')
        trainer.load_state_dict(saved['trainer'])
        trainer.q_target.load_state_dict(saved['q_target']);trainer.q_target.requires_grad_(False)
        start=saved['step'];evaluations=saved['evaluations'];audits=saved['audits'];losses=saved['losses']
        restore_rng(saved['rng'])
    tick=time.monotonic()
    for step in range(start+1,steps+1):
        idx=torch.as_tensor(np.random.randint(0,n,256),device=args.device)
        batch=[x[idx] for x in tensors]+[torch.zeros(256,device=args.device)]
        logs=trainer.train(batch)
        if not np.isfinite(logs['q_loss']+logs['value_loss']+logs['actor_loss']):
            raise FloatingPointError('RIQL loss is nonfinite')
        if step%10000==0 or step==steps:
            losses.append(dict(step=step,**{k:logs[k] for k in ['q_loss','value_loss','actor_loss','v_mean','advantage_mean']}))
            write_json(folder/'progress.json',dict(step=step,total_steps=steps,
                elapsed_seconds_this_process=time.monotonic()-tick,losses=losses[-1]))
            print(job['run_id'],'STEP',step,flush=True)
        if step in eval_steps and not args.skip_eval:
            value=evaluate_riql(env,actor,mean,std,1 if args.smoke else 10,job['seed']+10000,args.device)
            evaluations.append(dict(step=step,**value));write_json(folder/'evaluations.json',evaluations)
        if step==steps or (not args.smoke and step==800000):
            audits.append(riql_audit(trainer,tensors,truth,sigma,folder,step))
        if step%50000==0 or step in eval_steps or step==steps:
            save_checkpoint(checkpoint,dict(step=step,total_steps=steps,trainer=trainer.state_dict(),
                q_target=trainer.q_target.state_dict(),rng=rng_state(),evaluations=evaluations,
                audits=audits,losses=losses,obs_mean=mean,obs_std=std))
    values=[x['normalized_score'] for x in evaluations if x['step'] in primary]
    if not args.skip_eval and len(values)!=len(primary): raise RuntimeError('Missing primary evaluation checkpoints')
    return dict(job=job,updates=steps,qlearning_n=n,primary_score=float(np.mean(values)) if values else None,
        primary_steps=primary,evaluations=evaluations,audits=audits,losses=losses,
        completed=True,reportable=not args.smoke)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--official-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--smoke-steps',type=int,default=20)
    p.add_argument('--skip-eval',action='store_true')
    args=p.parse_args()
    if args.skip_eval and not args.smoke: raise ValueError('Only smoke may skip evaluation')
    import torch
    if not args.skip_eval:
        import d4rl
        import d4rl.gym_mujoco  # Register the legacy Gym environments.
        import gym
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(args.threads)
    protocol=json.loads((args.prepared/'protocol.json').read_text())
    jobs=json.loads((args.prepared/'jobs.json').read_text())
    job=next(x for x in jobs if x['run_id']==args.run_id)
    api=load_official(args.official_root)
    folder=args.prepared/('smoke_runs' if args.smoke else 'runs')/job['run_id']
    folder.mkdir(parents=True,exist_ok=True)
    data_dir=args.prepared/'data'/job['data_id']
    config=dict(job=job,protocol=protocol,official_root=str(args.official_root.resolve()),
        smoke=args.smoke,smoke_steps=args.smoke_steps if args.smoke else None,
        skip_eval=args.skip_eval,threads=args.threads,device=args.device)
    freeze(folder/'config.json',config)
    if (folder/'result.json').exists():
        print('Already complete',job['run_id'],flush=True);return
    with np.load(data_dir/'observed.npz') as data: observed={k:data[k].copy() for k in data.files}
    with np.load(data_dir/'truth.npz') as data: truth={k:data[k].copy() for k in data.files}
    seed_all(job['seed'])
    env=None if args.skip_eval else gym.make(job['task']+'-medium-v2')
    started=time.monotonic()
    try:
        result=train_riql(api,job,observed,truth,protocol,env,folder,args) if job['algorithm']=='riql' else train_rdt(api,job,observed,truth,protocol,env,folder,args)
        result['wall_seconds_this_invocation']=time.monotonic()-started
        result['config']=config
        write_json(folder/'result.json',result)
        print('COMPLETE',job['run_id'],'score',result['primary_score'],flush=True)
    finally:
        if env is not None:
            env.close()


if __name__=='__main__':
    main()
