"""Portable fixed-world torchrun/DDP trainer; no legacy equivalent epochs."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import time
import uuid
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from causal_population.model import CausalPopulationTransformer
from causal_population.loss import accepted_gaussian_terms
from causal_population.moe_loss import detached_router_sums, global_router_sums, distributed_moe_loss
from causal_population.precision import configure_precision, audit_hybrid_modules
from causal_population.checkpoint_io import atomic_torch_save
from .common import write_json, json_hash, rng_state, restore_rng, Events, source_fingerprint, compatible_run_identity
from .settings import checkpoint_percentages, load, experiment
from .index import SourceIndex
from .packing import EpochPlan, RankBatches
from .dataset import PackedDataset
from .metrics import Window, output_diagnostic_sums, report_output_diagnostics, gradient_groups


def all_equal(value,world):
    values=[None]*world
    if world>1:dist.all_gather_object(values,value)
    else:values=[value]
    if any(v!=values[0] for v in values):raise ValueError('Ranks disagree on config, source, plans or checkpoint identity')


def primary_action(fn,rank,world):
    """Propagate rank-zero IO/probe failures before anybody enters a new step."""
    result=[None,None]
    if rank==0:
        try:result[1]=fn()
        except Exception as error:result[0]=type(error).__name__+': '+str(error)
    if world>1:dist.broadcast_object_list(result,src=0)
    if result[0]:raise RuntimeError(result[0])
    return result[1]


def lr_at(transitions,total,t):
    if transitions<t['warmup_transitions']:
        return t['peak_lr']*transitions/max(1,t['warmup_transitions'])
    phase=min(1,max(0,(transitions-t['warmup_transitions'])/max(1,total-t['warmup_transitions'])))
    return t['min_lr']+(t['peak_lr']-t['min_lr'])*.5*(1+math.cos(math.pi*phase))


def finite_or_raise(value,device,kind,rank,world,events,step,epoch):
    failed=torch.tensor(int(not bool(torch.isfinite(value).all())),device=device)
    if world>1:dist.all_reduce(failed,op=dist.ReduceOp.MAX)
    if failed.item():
        if rank==0:events.emit('failure',step,epoch,reason='nonfinite_'+kind,**{'nonfinite_'+kind+'_count':1})
        raise FloatingPointError('Nonfinite '+kind+' on at least one rank; last healthy checkpoint retained')


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def restore_probe_reference(out,saved):
    """The next comparison must use the checkpoint's probe, not later work."""
    path=Path(out)/'last_probe_cases.json'
    value=saved.get('probe_reference')
    if 'probe_reference' not in saved:
        journal=Path(out)/'events.jsonl'
        if journal.exists():
            with journal.open() as f:
                for line in f:
                    row=json.loads(line)
                    if (row['kind']=='closed_loop' and row['global_step']<=saved['progress']['global_step']
                        and row['milestone']<=saved['progress']['last_probe_quarter']/4):value=row
    if value is not None:write_json(path,value)
    elif path.exists():path.unlink()


def link_checkpoint(version, destination):
    """Publish an alias atomically, including when replaying a saved step."""
    temporary = destination.with_suffix('.pt.link.tmp')
    temporary.unlink(missing_ok=True)
    try:
        os.link(version, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(out,model,optimizer,ex,c,run,progress,device,rank,world,weights_targets=(),save_resume=True):
    if save_resume:
        local_rng=rng_state(device)
        states=[None]*world if rank==0 else None
        if world>1:dist.gather_object(local_rng,states,dst=0)
        else:states=[local_rng]
    def save():
        payload={'format':'causal_population_checkpoint_v1','trainer_format':'source_pass_ddp_v1',
                 'config':ex.to_dict(),'source_config':c,'model':cpu_tree(model.state_dict()),
                 'run':run,'progress':progress,'world_size':world}
        reference=out/'last_probe_cases.json'
        payload['probe_reference']=json.loads(reference.read_text()) if reference.exists() else None
        for target in weights_targets:
            weights=dict(payload,weights_only=True,milestone_source_epoch=target)
            atomic_torch_save(weights,out/f'weights_epoch_{target:05.2f}.pt')
        if not save_resume:
            return None
        milestones=weights_targets if 'checkpoint_milestones' in c['monitoring'] else ()
        payload.update(optimizer=cpu_tree(optimizer.state_dict()),rng_by_rank=states,checkpoint_milestones=list(milestones))
        step=progress['global_step'];version=out/f'resume_step_{step:09d}.pt'
        atomic_torch_save(payload,version)
        for target in milestones:
            link_checkpoint(version,out/f'checkpoint_epoch_{target:05.2f}.pt')
        link_checkpoint(version,out/'last.pt')
        versions=sorted(out.glob('resume_step_*.pt'))
        for p in versions[:-c['training']['checkpoint_keep_last']]:p.unlink()
        return str(out/'last.pt')
    return primary_action(save,rank,world)


def physical_batches(sampler, size):
    """Each loader result fits one forward pass; the sampler owns the logical batch."""
    for indices in sampler:
        for start in range(0,len(indices),size):
            yield indices[start:start+size]


def global_batch_counts(batches,device,world):
    counts=torch.zeros(3,dtype=torch.int64)
    for batch in batches:
        live=batch['accepted'] & batch['alive_mask'] & batch['valid_mask'][...,None]
        coordinates=(live.sum(dim=(1,2))*batch['true_dim']).sum()
        counts+=torch.stack((coordinates,batch['source_count'].sum(),batch['valid_mask'].sum()))
    counts=counts.to(device)
    if world>1:dist.all_reduce(counts)
    return counts


def backward_update(batches,model,wrapped,device,ex,world,count,window,diagnose,check_loss):
    """Backpropagate one logical batch, keeping one microbatch graph resident.

    The router balance coefficient depends on hard selections in *all* the
    microbatches. Preview the first A-1, retain just their detached sums,
    backpropagate the last, then replay the previews with their original RNG.
    DDP reduces parameter gradients only on the final backward pass.
    """
    def to_device(batch):
        return {k:v.to(device,non_blocking=True) for k,v in batch.items()}

    def predict(module,batch):
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,
                            enabled=device.type=='cuda' and ex.train.amp_dtype=='bf16'):
            return module(batch['x'],batch['y'],batch['true_dim'],valid_mask=batch['valid_mask'],
                          segment_ids=batch['segment_ids'],alive_mask=batch['alive_mask'])

    def preview(host_batch):
        # Use the same grad-enabled forward kernels as the replay, even with
        # checkpointing/dropout. The returned sufficient statistics are detached.
        return detached_router_sums(predict(model,to_device(host_batch))['moe_stats'])

    prefix_sums=None
    if len(batches)>1:
        initial_rng=rng_state(device)
        for host_batch in batches[:-1]:
            sums=preview(host_batch)
            prefix_sums=sums if prefix_sums is None else prefix_sums+sums

    router_sums=None
    diagnostic_sums=None
    def backward_one(host_batch,sync):
        nonlocal router_sums,diagnostic_sums
        batch=to_device(host_batch)
        with wrapped.no_sync() if world>1 and not sync else nullcontext():
            pred=predict(wrapped,batch)
            numerator,_,terms=accepted_gaussian_terms(pred,batch['delta'],batch['accepted'],
                batch['true_dim'],batch['valid_mask'],batch['alive_mask'])
            if router_sums is None:
                router_sums=global_router_sums(pred['moe_stats'],prefix_sums)
            aux,moe=distributed_moe_loss(pred['moe_stats'],top_k=ex.model.moe_top_k,
                balance_coefficient=ex.model.moe_balance_coefficient,
                z_coefficient=ex.model.moe_z_coefficient,global_stats=router_sums)
            loss=numerator*(world/count.clamp_min(1)).to(numerator.dtype)+aux
            check_loss(loss)
            loss.backward()
        window.observe_batch(batch,terms)
        if diagnose:
            sums=output_diagnostic_sums(batch,pred,ex.model)
            diagnostic_sums=sums if diagnostic_sums is None else diagnostic_sums+sums
        return moe

    moe=backward_one(batches[-1],sync=len(batches)==1)
    if len(batches)>1:
        final_rng=rng_state(device)
        restore_rng(initial_rng,device)
        for i,host_batch in enumerate(batches[:-1]):
            backward_one(host_batch,sync=i==len(batches)-2)
        restore_rng(final_rng,device)
    return moe,diagnostic_sums


def run_training(args):
    c=load(args.config);t=c['training']
    checkpoint_marks=checkpoint_percentages(c)
    retain_milestones='checkpoint_milestones' in c['monitoring']
    rank=int(os.getenv('RANK','0'));world=int(os.getenv('WORLD_SIZE','1'));local=int(os.getenv('LOCAL_RANK','0'))
    accum=getattr(args,'grad_accum_steps',1)
    if accum<1:raise ValueError('grad_accum_steps must be positive')
    effective_local=args.packs_per_rank*accum
    effective_global=world*effective_local
    device=torch.device('cuda',local) if args.device=='cuda' else torch.device('cpu')
    if device.type=='cuda':torch.cuda.set_device(device)
    if world>1:dist.init_process_group('nccl' if device.type=='cuda' else 'gloo',timeout=timedelta(minutes=args.collective_timeout_minutes))
    torch.set_num_threads(1);configure_precision(c['execution']['amp_dtype'])
    if args.rank_cpu_sets:
        sets=args.rank_cpu_sets.split(';')
        if len(sets)!=int(os.getenv('LOCAL_WORLD_SIZE','1')):raise ValueError('Supply one CPU set per local rank')
        cpus={int(v) for v in sets[local].split(',')}
        if not cpus<=os.sched_getaffinity(0):raise ValueError('Requested CPUs outside permitted affinity')
        os.sched_setaffinity(0,cpus)
    source=SourceIndex(args.index)
    plans=json.loads((Path(args.plans)/'plans.json').read_text())
    if json_hash({k:v for k,v in plans.items() if k!='identity_sha256'})!=plans['identity_sha256']:
        raise ValueError('Plan-set metadata identity mismatch')
    if source.meta['runs']!=c['data']['expected_runs'] or source.meta['population_size']!=c['data']['population_size']:
        raise ValueError('Source count/population differs from configuration')
    if source.meta['dimensions']!=c['data']['dimensions']:raise ValueError('Source dimensions differ')
    if plans['source_identity']!=source.meta['identity_sha256'] or plans['global_batch']!=effective_global:
        raise ValueError('Plans do not match index/world/batch; prepare a new plan set')
    if len(plans['epochs'])!=t['epochs']:raise ValueError('Plan epoch count differs')
    identity={'source':source.meta['identity_sha256'],'plans':plans['identity_sha256'],
              'config':json_hash(c),'world':world,'packs_per_rank':args.packs_per_rank,
              'code':source_fingerprint()}
    if accum!=1:identity['grad_accum_steps']=accum
    all_equal(identity,world)
    # The shared preparer publishes each index/plan atomically with digests.
    # Check identities and dimensions here without rescanning large files on each node.
    error=None
    probe_hash=None
    if local==0:
        try:
            if not args.smoke:
                receipt=Path(args.probe_root)/'array_hashes.json'
                probe_hash=json_hash(json.loads(receipt.read_text()))
            from .storage import load as load_storage
            load_storage(args.index,source.meta)
            for ep,h in enumerate(plans['epochs'],1):
                plan=EpochPlan(Path(args.plans)/f'epoch_{ep:03d}')
                if plan.meta['identity_sha256']!=h:raise ValueError('Plan set/member mismatch')
                if (plan.meta['epoch'],plan.meta['seed'],plan.meta['packed_steps'],plan.meta['lookahead'])!=(
                    ep,t['seed'],c['sampling']['packed_steps'],c['sampling']['lookahead']):
                    raise ValueError('Plan sampling protocol differs from configuration')
        except Exception as e:error=type(e).__name__+': '+str(e)
    reports=[None]*world
    if world>1:dist.all_gather_object(reports,(error,probe_hash))
    else:reports=[(error,probe_hash)]
    errors=[err for err,_ in reports if err]
    if any(errors):raise ValueError('Node preflight failed: '+str(errors))
    probe_hashes={digest for _,digest in reports if digest is not None}
    if len(probe_hashes)>1:raise ValueError('Nodes have different diagnostic corpora; copy the prepared probe directory to each node')
    probe_hash=next(iter(probe_hashes),None)
    out=Path(args.out);lock=None
    def setup():
        nonlocal lock
        if out.exists() and any(out.iterdir()) and not args.resume:
            raise FileExistsError('Fresh training requires a new empty output directory')
        out.mkdir(parents=True,exist_ok=True)
        lock=open(out/'.training.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'STOP_REQUESTED').exists():raise ValueError('Move STOP_REQUESTED aside explicitly before resume')
        run=json.loads((out/'run.json').read_text()) if args.resume else {'id':uuid.uuid4().hex[:20],**identity,'created':time.time()}
        if probe_hash is not None and not args.resume:run['probe_corpus_sha256']=probe_hash
        if probe_hash is not None and run.get('probe_corpus_sha256',probe_hash)!=probe_hash:
            raise ValueError('Diagnostic corpus differs from the one used to start this run')
        if not compatible_run_identity(run,identity):raise ValueError('Run identity mismatch (code/config/source/plan/world/batch)')
        write_json(out/'run.json',run);write_json(out/'config.json',c)
        return run
    run=primary_action(setup,rank,world);events=Events(out) if rank==0 else None
    progress={'global_step':0,'epoch':1,'next_update':0,'sources_seen_in_epoch':0,'transitions_seen':0,
              'source_epoch':0.,'last_probe_quarter':0,'last_weights_half':0}
    ex=experiment(c,args.packs_per_rank)
    random.seed(t['seed']);np.random.seed(t['seed']);torch.manual_seed(t['seed'])
    model=CausalPopulationTransformer(ex.model,activation_checkpointing=ex.train.activation_checkpointing,
        checkpoint_policy=ex.train.checkpoint_policy,temporal_fused_qkv=ex.train.temporal_fused_qkv).to(device)
    model.inference_amp_dtype=ex.train.amp_dtype
    optimizer=torch.optim.AdamW(model.parameters(),lr=t['peak_lr'],weight_decay=t['weight_decay'],
        fused=True if device.type=='cuda' and ex.train.fused_optimizer else None)
    resume_rng=None
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=False,mmap=True)
        if saved.get('trainer_format')!='source_pass_ddp_v1' or saved.get('weights_only'):
            raise ValueError('Resume requires a complete source-pass checkpoint, not weights or a legacy run')
        if saved['run']!=run or saved['world_size']!=world:raise ValueError('Resume run/world mismatch')
        all_equal(saved['progress'],world)
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        progress=saved['progress'];resume_rng=saved['rng_by_rank'][rank]
        primary_action(lambda:restore_probe_reference(out,saved),rank,world)
        del saved
    wrapped=DDP(model,device_ids=[local] if device.type=='cuda' else None,
                broadcast_buffers=False,gradient_as_bucket_view=ex.train.ddp_gradient_as_bucket_view) if world>1 else model
    random.seed(t['seed']+rank);np.random.seed(t['seed']+rank);torch.manual_seed(t['seed']+rank)
    if resume_rng is not None:restore_rng(resume_rng,device)
    local_stop=False
    def request_stop(signum,frame):
        nonlocal local_stop
        local_stop=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    last_status_write=0.
    def state(phase,**values):
        nonlocal last_status_write
        if rank==0:
            write_json(out/'status.json',dict(state=phase,updated=time.time(),**progress,**values))
            last_status_write=time.monotonic()
    def stop():
        flag=torch.tensor(int(local_stop or (rank==0 and (out/'STOP_REQUESTED').exists())),device=device)
        if world>1:dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        return bool(flag)
    calls,handles=({},[])
    if args.smoke and device.type=='cuda' and ex.train.amp_dtype=='bf16':calls,handles=audit_hybrid_modules(model)
    state('running');start_step=progress['global_step'];window=Window(device);last=time.monotonic()
    if rank==0 and args.resume:events.emit('resume',progress['global_step'],progress['source_epoch'],
                                         resume_from_step=progress['global_step'],checkpoint=str(args.resume))
    if rank==0:events.emit('runtime',progress['global_step'],progress['source_epoch'],phase='running',world_size=world,
                           packs_per_rank=args.packs_per_rank,grad_accum_steps=accum,effective_global_batch=effective_global,
                           executing_code=identity['code'],workers_per_rank=args.workers,prefetch=args.prefetch,
                           parameters=sum(p.numel() for p in model.parameters()),run_id=run['id'])
    try:
        for epoch in range(progress['epoch'],t['epochs']+1):
            dataset=PackedDataset(args.index,Path(args.plans)/f'epoch_{epoch:03d}',args.data_root,ex.model.model_dim,ex.data.archive_cache)
            plan=dataset.plan
            sampler=RankBatches(plan,effective_local,rank,world,progress['next_update'])
            if accum>1:sampler=physical_batches(sampler,args.packs_per_rank)
            loader=DataLoader(dataset,batch_sampler=sampler,num_workers=args.workers,pin_memory=device.type=='cuda',
                generator=torch.Generator().manual_seed(t['seed']+epoch*1009+rank),
                **({'prefetch_factor':args.prefetch,'persistent_workers':True} if args.workers else {}))
            if rank==0:events.emit('coverage',progress['global_step'],progress['source_epoch'],**plan.meta)
            iterator=iter(loader)
            for update in range(progress['next_update'],plan.meta['updates']):
                batches=[next(iterator) for _ in range(accum)]
                started=time.monotonic();wait=started-last
                loaded=global_batch_counts(batches,device,world)
                count=loaded[0].double()
                sources,transitions=plan.batch_counts(update)
                if int(loaded[1])!=sources or int(loaded[2])!=transitions:
                    raise RuntimeError('Loaded source/transition count differs from the global plan')
                end_seen=progress['transitions_seen']+transitions
                lr=lr_at(end_seen,plans['total_transitions'],t)
                for group in optimizer.param_groups:group['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                step=progress['global_step']+1
                diagnose=step%t['diagnostics_every']==0
                def check_loss(loss):
                    finite_or_raise(loss,device,'loss',rank,world,events,progress['global_step'],progress['source_epoch'])
                moe,diagnostic_sums=backward_update(batches,model,wrapped,device,ex,world,count,window,diagnose,check_loss)
                del batches
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t['grad_clip'],error_if_nonfinite=False)
                finite_or_raise(norm,device,'gradient',rank,world,events,progress['global_step'],progress['source_epoch'])
                optimizer.step()
                progress['global_step']+=1;step=progress['global_step']
                progress['next_update']=update+1;progress['transitions_seen']=end_seen
                progress['sources_seen_in_epoch']+=sources
                progress['source_epoch']=epoch-1+progress['sources_seen_in_epoch']/plan.meta['used_sources']
                if rank==0 and time.monotonic()-last_status_write>=30:state('running')
                end_epoch=update+1==plan.meta['updates']
                if end_epoch and progress['sources_seen_in_epoch']!=plan.meta['used_sources']:raise AssertionError('Source accounting mismatch')
                window.observe_step(norm,moe,wait,time.monotonic()-started)
                stopping=stop() or (args.smoke and step-start_step>=args.max_updates)
                used=plan.meta['used_sources']
                seen=progress['sources_seen_in_epoch']
                previous_percent=100*(epoch-1)+100*(seen-sources)//used
                percent=100*(epoch-1)+100*seen//used
                quarter=percent//25
                if step%t['log_every']==0 or end_epoch or stopping:
                    row=window.report(t['grad_clip'],ex.model.population_size)
                    # Global interval speed includes the slowest rank's wall time.
                    elapsed=torch.tensor(sum(window.seconds)+sum(window.wait),device=device)
                    if world>1:dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
                    row.update(lr=lr,transitions_seen=end_seen,transitions_per_second=row['transitions_in_window']/max(float(elapsed),1e-9),
                        layer_expert_fraction=moe['moe_load'].tolist(),moe_empty_experts=float(moe['moe_empty_experts']),
                        moe_load_entropy=float(moe['moe_load_entropy']))
                    if rank==0:events.emit('train',step,progress['source_epoch'],**row)
                    window.clear();state('running',nll=row['nll'],grad_norm=row['grad_norm_max'])
                if diagnose:
                    diagnostics=report_output_diagnostics(diagnostic_sums)
                    memory=torch.tensor([torch.cuda.max_memory_allocated(device)/2**30,
                                         torch.cuda.max_memory_reserved(device)/2**30] if device.type=='cuda' else [0.,0.],device=device)
                    memories=[torch.zeros_like(memory) for _ in range(world)]
                    if world>1:dist.all_gather(memories,memory)
                    else:memories=[memory]
                    if rank==0:events.emit('diagnostics',step,progress['source_epoch'],**diagnostics,rank_memory_gib=[m.tolist() for m in memories])
                    if rank==0:events.emit('gradient_groups',step,progress['source_epoch'],preclip_l2=gradient_groups(model,norm,t['grad_clip']))
                weights_targets=[]
                if not args.smoke:
                    weights_targets=[mark/100 for mark in checkpoint_marks if previous_percent<mark<=percent]
                half_due=not args.smoke and quarter//2>progress['last_weights_half']
                if half_due:
                    progress['last_weights_half']=quarter//2
                # A stop can coincide with the final update. Finish a due probe
                # on these exact weights before publishing the resumable state.
                if not args.smoke and quarter>progress['last_probe_quarter']:
                    state('evaluating')
                    from .probes import evaluate
                    for q in range(progress['last_probe_quarter']+1,quarter+1):
                        primary_action(lambda:evaluate(model,ex,args.probe_root,events,out,step,progress['source_epoch'],q/4,device),rank,world)
                        progress['last_probe_quarter']=q
                    state('running')
                save_resume=(step%t['checkpoint_every']==0 or end_epoch or stopping or half_due
                             or (retain_milestones and bool(weights_targets)))
                if save_resume or weights_targets:
                    state('saving')
                    latest=save_checkpoint(out,model,optimizer,ex,c,run,progress,device,rank,world,weights_targets,save_resume)
                    if rank==0:events.emit('checkpoint',step,progress['source_epoch'],resume_checkpoint=latest,
                                           weights_epochs=weights_targets,checkpoint_epochs=weights_targets if retain_milestones else [])
                    state('running',**({'latest_checkpoint':latest} if latest else {}))
                last=time.monotonic()
                if stopping:
                    phase='smoke_complete' if args.smoke and not local_stop and not (out/'STOP_REQUESTED').exists() else 'stopped'
                    state(phase,latest_checkpoint=str(out/'last.pt'))
                    if rank==0:
                        events.emit('runtime',step,progress['source_epoch'],phase=phase)
                        write_json(out/'execution_audit.json',{'module_calls':dict(calls),'temporal_fp32_calls':[b.temporal_attention.fp32_sdpa_calls for b in model.blocks],
                            'packed_dispatch_calls':[b.ffn.packed_dispatch_calls for b in model.blocks],
                            'parameter_dtype':str(next(model.parameters()).dtype),
                            'all_gradient_fp32':all(p.grad is None or p.grad.dtype==torch.float32 for p in model.parameters())})
                    return
            dataset.close();del iterator,loader,dataset
            progress.update(epoch=epoch+1,next_update=0,sources_seen_in_epoch=0)
        state('complete',latest_checkpoint=str(out/'last.pt'))
        if rank==0:events.emit('runtime',progress['global_step'],progress['source_epoch'],phase='complete')
    except BaseException as error:
        if rank==0:
            state('failed',error=type(error).__name__+': '+str(error))
            events.emit('failure',progress['global_step'],progress['source_epoch'],error=type(error).__name__+': '+str(error))
        raise
    finally:
        for handle in handles:handle.remove()
        if lock is not None:lock.close()


def main():
    p=argparse.ArgumentParser()
    for name in ('config','index','plans','data-root','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--grad-accum-steps',type=int,default=1)
    p.add_argument('--packs-per-rank',type=int,required=True);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--prefetch',type=int,default=2);p.add_argument('--resume')
    p.add_argument('--probe-root',default='inputs/analytic_probe');p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true');p.add_argument('--max-updates',type=int,default=0)
    p.add_argument('--rank-cpu-sets');p.add_argument('--collective-timeout-minutes',type=int,default=60)
    a=p.parse_args()
    if a.packs_per_rank<1 or a.grad_accum_steps<1 or a.workers<0 or a.prefetch<1:p.error('Invalid batch/accumulation/workers/prefetch')
    if a.smoke!=(a.max_updates>0):p.error('Bounded execution requires --smoke --max-updates N')
    try:run_training(a)
    finally:
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
