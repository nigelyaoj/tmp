from collections import OrderedDict
import hashlib
import io
import os
from pathlib import Path
import tarfile
import numpy as np
import torch
from torch.utils.data import Dataset
from .index import SourceIndex
from .packing import EpochPlan
from .storage import load as load_storage


class PackedDataset(Dataset):
    def __init__(self,index,plan,data_root,model_dim,archive_cache=4):
        self.index=SourceIndex(index,data_root);self.plan=EpochPlan(plan)
        self.width=model_dim;self.limit=archive_cache;self.archives=OrderedDict()
        self.locations=load_storage(index,self.index.meta)
        if self.index.meta['identity_sha256']!=self.plan.meta['source_identity']:
            raise ValueError('Source/plan mismatch')

    def __len__(self):return self.plan.meta['kept_packs']
    def __getstate__(self):
        state=self.__dict__.copy();state['archives']=OrderedDict();state['locations']=None;return state
    def __setstate__(self,state):
        self.__dict__.update(state);self.locations=load_storage(self.index.directory,self.index.meta)
    def close(self):
        for handle in self.archives.values():
            if isinstance(handle,int):os.close(handle)
            else:handle.close()
        self.archives.clear()
        self.index.close()

    def read_source(self,index):
        r=self.index.record(index);path=r['path'];member=r['storage_member']
        if member:
            if not path.endswith('.tar'):raise ValueError('Random-access training requires uncompressed TAR containers')
            if path not in self.archives:
                self.archives[path]=os.open(path,os.O_RDONLY) if self.locations is not None else tarfile.open(path,'r:')
                while len(self.archives)>self.limit:
                    handle=self.archives.popitem(last=False)[1]
                    if isinstance(handle,int):os.close(handle)
                    else:handle.close()
            self.archives.move_to_end(path)
            if self.locations is not None:
                position=self.locations[int(index)];size=int(position['size'])
                if size<=0:raise ValueError('Missing indexed TAR payload')
                payload=os.pread(self.archives[path],size,int(position['offset']))
                if len(payload)!=size:raise ValueError('Truncated indexed TAR payload')
            else:
                info=self.archives[path].getmember(member)
                if not info.isfile():raise ValueError('NPZ member is not a regular file')
                with self.archives[path].extractfile(info) as stream:payload=stream.read()
        else:payload=Path(path).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=r['payload_sha256']:
            raise ValueError('Payload hash mismatch: '+path+':'+member)
        t,n,d=self.index.meta['transitions'],self.index.meta['population_size'],r['dim']
        expected={'populations':(np.dtype('float32'),(t+1,n,d)),
                  'transition_delta':(np.dtype('float32'),(t,n,d)),
                  'fitnesses':(np.dtype('float64'),(t+1,n)), 'moved':(np.dtype('bool'),(t,n))}
        with np.load(io.BytesIO(payload),allow_pickle=False) as raw:
            values={k:raw[k] for k in expected}
            alive=raw['alive_mask'] if 'alive_mask' in raw else None
            for key,(dtype,shape) in expected.items():
                a=values[key]
                if a.dtype!=dtype or a.shape!=shape:
                    raise ValueError('Invalid array dtype/shape: '+key+' '+str(r))
            for key in ('protocol_sha256','recipe_id','problem_hash'):
                if key in raw and str(raw[key].item())!=r[key]:raise ValueError('NPZ/manifest metadata mismatch: '+key)
        x,y,delta,moved=(values[k] for k in ('populations','fitnesses','transition_delta','moved'))
        if alive is not None:
            if (alive.dtype!=np.bool_ or alive.shape!=(t+1,n) or np.any(alive.sum(axis=1)<2)
                    or np.any(alive[1:] & ~alive[:-1])):
                raise ValueError('Invalid state-aligned alive_mask or reactivated slot')
            values['alive_mask']=alive
        live_x=x if alive is None else x[alive]
        live_y=y if alive is None else y[alive]
        live_delta=delta if alive is None else delta[alive[:-1]]
        if not all(np.isfinite(a).all() for a in (live_x,live_y,live_delta)):
            raise ValueError('Nonfinite active trajectory value: '+str(r))
        if np.max(np.abs(live_x))>1.001:raise ValueError('Coordinates must be normalized to [-1,1]')
        rejected=~moved
        # Deltas describe this generation's parent/child selection, even for a
        # slot that is retired before the next state is stored.
        if np.any(delta[rejected if alive is None else rejected & alive[:-1]]!=0):
            raise ValueError('Rejected parents must have zero delta')
        before,after,old_y,new_y,observed_delta=x[:-1],x[1:],y[:-1],y[1:],delta
        if alive is not None:
            retained=alive[1:]
            before,after,old_y,new_y,observed_delta,rejected=(
                a[retained] for a in (before,after,old_y,new_y,observed_delta,rejected))
        if np.any(new_y>old_y):raise ValueError('Post-selection fitness increased')
        if np.any(after[rejected]!=before[rejected]) or np.any(new_y[rejected]!=old_y[rejected]):
            raise ValueError('Rejected rows violate post-selection contract')
        if np.max(np.abs(before.astype(np.float64)+observed_delta.astype(np.float64)-after))>4*np.finfo(np.float32).eps:
            raise ValueError('Stored delta fails accepted-state reconstruction tolerance')
        return values,r

    def __getitem__(self,i):
        pack,entries=self.plan.pack(i);t=self.plan.meta['packed_steps'];n=self.index.meta['population_size'];d=int(pack['dim'])
        x=np.zeros((t,n,self.width),np.float32);delta=np.zeros_like(x);y=np.zeros((t,n),np.float64)
        moved=np.zeros((t,n),bool);alive=np.zeros((t,n),bool);valid=np.zeros(t,bool);segment=np.full(t,-1,np.int64)
        generations=np.zeros(t,np.int64);history=np.zeros(t,np.int64);offset=0
        for sid,entry in enumerate(entries):
            raw,r=self.read_source(int(entry['source']));start=int(entry['start']);length=t-start
            if r['dim']!=d:raise ValueError('Mixed dimensions inside a pack')
            sl=slice(offset,offset+length)
            x[sl,:,:d]=raw['populations'][start:-1];delta[sl,:,:d]=raw['transition_delta'][start:]
            y[sl]=raw['fitnesses'][start:-1];moved[sl]=raw['moved'][start:];valid[sl]=True;segment[sl]=sid
            alive[sl]=raw['alive_mask'][start:-1] if 'alive_mask' in raw else True
            generations[sl]=np.arange(start,t);history[sl]=np.arange(1,length+1);offset+=length
        if offset!=pack['steps']:raise ValueError('Pack accounting mismatch')
        return {k:torch.from_numpy(v) for k,v in {'x':x,'y':y,'delta':delta,'accepted':moved,
                'valid_mask':valid,'alive_mask':alive,'segment_ids':segment,'generation_index':generations,'history_length':history}.items()} | {
                'true_dim':torch.tensor(d), 'source_count':torch.tensor(len(entries)), 'pack_index':torch.tensor(i)}
