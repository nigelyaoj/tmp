"""Detached diagnostics; all statistics refer to valid, non-padding tokens."""
import math
import numpy as np
import torch
import torch.distributed as dist


def reduce(tensor):
    if dist.is_initialized(): dist.all_reduce(tensor)
    return tensor


class Window:
    def __init__(self,device):
        self.device=device;self.clear()
    def clear(self):
        self.totals=torch.zeros(8,dtype=torch.float64,device=self.device)
        self.groups=torch.zeros((3,100,2),dtype=torch.float64,device=self.device)
        self.norms=[];self.aux=[];self.wait=[];self.seconds=[]
    def observe_batch(self,batch,metrics):
        excluded=((~batch['alive_mask']) & batch['valid_mask'][...,None]).sum()
        self.totals+=torch.stack([metrics[k] for k in ('nll_sum','coordinate_count','relative_error2_sum','relative_std_sum','accepted_rows')]+[
            batch['valid_mask'].sum().double(),batch['source_count'].sum().double(),excluded.double()])
        for i,labels in enumerate((batch['true_dim'][:,None].expand_as(batch['valid_mask'])-1,
                                  batch['generation_index'],batch['history_length'].clamp_min(1)-1)):
            self.groups[i,:,0].scatter_add_(0,labels.flatten(),metrics['per_position_nll_sum'].flatten())
            self.groups[i,:,1].scatter_add_(0,labels.flatten(),metrics['per_position_count'].flatten())
    def observe_step(self,norm,moe,wait,seconds):
        self.norms.append(float(norm));self.aux.append([float(moe[k]) for k in ('moe_aux_loss','moe_balance','moe_z')])
        self.wait.append(wait);self.seconds.append(seconds)
    def report(self,clip,population):
        t=reduce(self.totals.clone()).tolist();g=reduce(self.groups.clone()).cpu().numpy()
        row={'nll':t[0]/max(t[1],1),'accepted_coordinates':int(t[1]),
             'relative_rmse':math.sqrt(t[2]/max(t[1],1)),'predicted_sigma_mean':t[3]/max(t[1],1),
             'accepted_fraction':t[4]/max(t[5]*population-t[7],1),
             'transitions_in_window':int(t[5]),'sources_in_window':int(t[6]),
             'grad_norm_mean':float(np.mean(self.norms)),'grad_norm_p95':float(np.quantile(self.norms,.95)),
             'grad_norm_max':max(self.norms),'grad_clipping_fraction':float(np.mean(np.array(self.norms)>clip)),
             'seconds_per_update':float(np.mean(self.seconds)),'data_wait_seconds_per_update':float(np.mean(self.wait)),
             'nonfinite_loss_count':0,'nonfinite_gradient_count':0}
        row.update(zip(('moe_aux_loss','moe_balance','moe_z'),np.mean(self.aux,axis=0).tolist()))
        row['nll_plus_aux']=row['nll']+row['moe_aux_loss']
        for name,a in zip(('dimension','generation','history'),g):
            row['nll_by_'+name]={str(i+(name!='generation')):float(n/c) for i,(n,c) in enumerate(a) if c}
        return row


@torch.no_grad()
def output_diagnostic_sums(batch,pred,c):
    # Identical deterministic stride on every step; no consumption of training RNG.
    valid=batch['valid_mask'][:,::8]
    dims=torch.arange(c.model_dim,device=valid.device)[None]<batch['true_dim'][:,None]
    mask=batch['accepted'][:,::8,::8,None]&valid[:,:,None,None]&dims[:,None,None,:]
    mask=mask & batch['alive_mask'][:,::8,::8,None]
    mean=pred['relative_mean'][:,::8,::8].detach().float()
    lv=pred['relative_log_var'][:,::8,::8].detach().float()
    scale=pred['delta_scale'][:,::8].detach().float()
    target=batch['delta'][:,::8,::8]/scale[:,:,None,:]
    return torch.stack([mask.sum(),torch.where(mask,mean.square(),0).sum(),torch.where(mask,target.square(),0).sum(),
        torch.where(mask,torch.exp(lv*.5),0).sum(),(mask&(lv<=c.log_var_min+.1)).sum(),
        (mask&(lv>=c.log_var_max-.1)).sum()]).double()


def report_output_diagnostics(sums):
    vals=reduce(sums).tolist()
    return {'sampled_coordinates':int(vals[0]),'predicted_mean_rms':math.sqrt(vals[1]/max(vals[0],1)),
            'target_delta_rms':math.sqrt(vals[2]/max(vals[0],1)),'sigma_mean':vals[3]/max(vals[0],1),
            'sigma_at_lower_bound_fraction':vals[4]/max(vals[0],1),'sigma_at_upper_bound_fraction':vals[5]/max(vals[0],1),
            'sampling_stride':8}


@torch.no_grad()
def gradient_groups(model,raw_norm,clip):
    """Reconstruct preclip group norms using the common clip coefficient."""
    groups={}
    for name,p in model.named_parameters():
        if p.grad is None:continue
        if name.startswith('blocks.'):
            layer=name.split('.')[1]
            kind='router' if '.router.' in name else ('experts' if '.experts.' in name else 'attention_and_norm')
            key='layer_'+layer+'/'+kind
        else:key='embeddings_and_heads'
        groups.setdefault(key,[]).append(torch.linalg.vector_norm(p.grad.detach()))
    coefficient=min(1.,clip/(float(raw_norm)+1e-6))
    return {key:float(torch.linalg.vector_norm(torch.stack(values)))/coefficient for key,values in groups.items()}
