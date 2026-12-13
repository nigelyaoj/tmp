"""Lossless contextual evaluation records and cycle-boundary resume state."""
import io,json
from pathlib import Path
import numpy as np
from selection import atomic_json


def save_npz(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temp.replace(path)


def reconstruct(record,visit,origin):
    group=record['groups'][visit,:int(record['group_sizes'][visit])]
    count=int(record[origin+'_counts'][visit])
    points=np.repeat(record['contexts'][visit:visit+1],count,axis=0)
    points[:,group]=record[origin+'_x'][visit,:count,:len(group)]
    return points,record[origin+'_y'][visit,:count]


def run(problem,propose,folder,*,seed,dimension,budget=100000,capacity=50,population_size=100,signature='',stop_check=None,grouping=None,cycle_observer=None):
    """Native-context CCGA; true evaluated parents + children; reset AM per visit."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    n=population_size;d=dimension;k=(d+capacity-1)//capacity
    lb,ub=np.asarray(problem.lower_bounds),np.asarray(problem.upper_bounds)
    rng=np.random.default_rng(seed);grng=np.random.default_rng(seed^0xA2F15EED)
    latest=folder/'latest.json'
    resumed=latest.exists();physical_start=int(problem.evaluations)
    if resumed:
        meta=json.loads(latest.read_text())
        if meta['signature']!=signature:raise RuntimeError('resume signature mismatch')
        with np.load(folder/meta['chunk'],allow_pickle=False) as z:
            p=z['storage_population_not_jointly_evaluated'].copy();context=z['best_evaluated_x'].copy()
            best=float(z['best_y']);fe=int(z['evaluations']);calls=int(z['am_calls']);cycle=int(z['cycle'])+1
            grng.bit_generator.state=json.loads(str(z['group_rng_state']))
            rng.bit_generator.state=json.loads(str(z['init_rng_state']))
        if fe>=budget:return dict(evaluations=fe,best=best,am_calls=calls,cycles=cycle,resumed=True)
    else:
        p=rng.uniform(lb,ub,size=(n,d));y=problem.eval_many(p)
        if len(y)!=n or not np.isfinite(y).all():raise ValueError('invalid initial evaluation')
        fe=n;idx=int(np.argmin(y));context=p[idx].copy();best=float(y[idx]);calls=0;cycle=0
        save_npz(folder/'initial.npz',X=p,y=y,lower=lb,upper=ub,seed=np.int64(seed))
    start_fe=fe
    while fe<budget:
        if stop_check is not None:stop_check()
        if grouping is not None and cycle>0:
            meta=json.loads(latest.read_text())
            groups=[np.asarray(g,dtype=np.int64) for g in grouping(folder/meta['chunk'],cycle,lb,ub)]
            if len(groups)!=k or sorted(np.concatenate(groups).tolist())!=list(range(d)) or sorted(map(len,groups))!=sorted(__import__('partition').capacities(d,capacity).tolist()):
                raise ValueError('invalid learned partition')
        else:
            from partition import random_partition
            from protocol import canonical
            labels=canonical(random_partition(d,grng,cap=capacity))
            groups=[np.flatnonzero(labels==i) for i in range(k)]
        contexts=[];px=[];py=[];ox=[];oy=[];pc=[];oc=[];survivors=[];visited=[];curve_fe=[];curve_best=[]
        complete=True
        for group in groups:
            if fe>=budget:complete=False;break
            c=context.copy();parent=p[:,group].copy();m=min(n,budget-fe)
            full=np.repeat(c[None],m,axis=0);full[:,group]=parent[:m]
            parent_y=np.asarray(problem.eval_many(full));fe+=m
            curve_fe.append(fe);curve_best.append(min(best,float(parent_y.min())))
            if not np.isfinite(parent_y).all():raise FloatingPointError('nonfinite parents')
            count=0;child=np.full((n,len(group)),np.nan);child_y=np.full(n,np.nan)
            if m==n and budget-fe>=n:
                calls+=1
                child=np.asarray(propose(parent,parent_y,group,lb[group],ub[group],seed+104729*calls),dtype=np.float64)
                if child.shape!=parent.shape or not np.isfinite(child).all() or np.any(child<lb[group]) or np.any(child>ub[group]):
                    raise ValueError('invalid AM proposal')
                full=np.repeat(c[None],n,axis=0);full[:,group]=child
                child_y=np.asarray(problem.eval_many(full));fe+=n;count=n
                if not np.isfinite(child_y).all():raise FloatingPointError('nonfinite children')
                values=np.concatenate((parent_y,child_y));vectors=np.concatenate((parent,child))
                keep=np.argsort(values,kind='stable')[:n];p[:,group]=vectors[keep]
                best_idx=int(np.argmin(values))
                if values[best_idx]<best:best=float(values[best_idx]);context[group]=vectors[best_idx]
                curve_fe.append(fe);curve_best.append(best)
            else:
                if budget-fe:raise ValueError('unsupported partial child batch in fixed 100K collection')
                keep=np.arange(n)
                idx=int(np.argmin(parent_y))
                if parent_y[idx]<best:best=float(parent_y[idx]);context[group]=parent[idx]
                complete=False
            padded_y=np.full(n,np.nan);padded_y[:m]=parent_y
            contexts.append(c);visited.append(group);px.append(parent);py.append(padded_y)
            ox.append(child);oy.append(child_y);pc.append(m);oc.append(count);survivors.append(keep)
        if len(visited)!=k:complete=False
        chunk=f'cycle_{cycle:05d}.npz'
        sizes=np.asarray([len(g) for g in visited],np.int64)
        packed_groups=np.full((len(visited),capacity),-1,np.int64)
        packed_parent=np.full((len(visited),n,capacity),np.nan)
        packed_child=np.full((len(visited),n,capacity),np.nan)
        for j,g in enumerate(visited):
            packed_groups[j,:len(g)]=g;packed_parent[j,:,:len(g)]=px[j];packed_child[j,:,:len(g)]=ox[j]
        save_npz(folder/chunk,groups=packed_groups,group_sizes=sizes,contexts=np.asarray(contexts),
            parent_x=packed_parent,parent_y=np.asarray(py),offspring_x=packed_child,offspring_y=np.asarray(oy),
            parent_counts=np.asarray(pc),offspring_counts=np.asarray(oc),survivors=np.asarray(survivors),
            curve_fe=np.asarray(curve_fe),curve_best=np.asarray(curve_best),
            storage_population_not_jointly_evaluated=p,best_evaluated_x=context,best_y=np.float64(best),
            evaluations=np.int64(fe),am_calls=np.int64(calls),cycle=np.int64(cycle),complete=np.bool_(complete),
            group_rng_state=np.asarray(json.dumps(grng.bit_generator.state)),
            init_rng_state=np.asarray(json.dumps(rng.bit_generator.state)),
            signature=np.asarray(signature),calibration_evaluations=np.int64(getattr(problem,'calibration_evaluations',0)))
        atomic_json(latest,dict(chunk=chunk,signature=signature,evaluations=fe,am_calls=calls,
                               cycle=cycle,complete=complete,best=best))
        if cycle_observer is not None:cycle_observer(folder/chunk)
        cycle+=1
    expected_physical=fe-start_fe+(0 if resumed else n)
    if int(problem.evaluations)-physical_start!=expected_physical:
        raise RuntimeError('external/internal FE accounting mismatch')
    return dict(evaluations=fe,best=best,am_calls=calls,cycles=cycle,resumed=resumed,
                physical_evaluations_this_attempt=int(problem.evaluations),
                calibration_evaluations=int(getattr(problem,'calibration_evaluations',0)))
