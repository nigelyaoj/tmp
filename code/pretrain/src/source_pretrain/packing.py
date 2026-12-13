"""One source pass per epoch; whole suffixes; ONE globally dropped pack tail.

Plans live on disk. Only one dimension's numeric permutation is held in RAM;
training workers mmap the current plan. No source dictionaries/ten-epoch arrays
are copied into every DDP/DataLoader process.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .common import sha256, json_hash, write_json
from .index import SourceIndex

ENTRY = np.dtype([('source', '<u4'), ('start', 'u1')])
PACK = np.dtype([('offset', '<u8'), ('count', '<u2'), ('dim', '<u2'), ('steps', '<u2')])


def build_epoch(index_dir, output, *, epoch, seed, global_batch, packed_steps=99, lookahead=32):
    output = Path(output)
    if output.exists(): raise FileExistsError(output)
    if min(epoch, global_batch, packed_steps, lookahead) < 1: raise ValueError('Invalid plan settings')
    source = SourceIndex(index_dir)
    if packed_steps != source.meta['transitions']: raise ValueError('Packing horizon mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=output.name+'.building-', dir=output.parent))
    entries = packs = 0
    with open(temp/'entries.bin','wb') as ef, open(temp/'raw_packs.bin','wb') as pf:
        for dim in source.meta['dimensions']:
            ids = np.fromfile(Path(index_dir)/f'dim_{dim}.bin', dtype='<u4')
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, dim, 1]))
            rng.shuffle(ids)
            starts = rng.integers(0, packed_steps, size=len(ids), dtype=np.uint8)
            queue, cursor = [], 0
            while cursor < len(ids) or queue:
                while cursor < len(ids) and len(queue) < lookahead:
                    queue.append((int(ids[cursor]), int(starts[cursor]))); cursor += 1
                selected = [queue.pop(0)]
                used = packed_steps - selected[0][1]
                while queue:
                    fits = [(packed_steps-start, -i, i) for i, (_,start) in enumerate(queue)
                            if packed_steps-start <= packed_steps-used]
                    if not fits: break
                    i = max(fits)[2]; item = queue.pop(i); selected.append(item)
                    used += packed_steps-item[1]
                ef.write(np.asarray(selected,dtype=ENTRY).tobytes())
                pf.write(np.array([(entries,len(selected),dim,used)],dtype=PACK).tobytes())
                entries += len(selected); packs += 1
    if entries != len(source): raise AssertionError('Not exactly one suffix per source')
    if packs < global_batch: raise ValueError('Source pass cannot form one global batch')
    raw = np.memmap(temp/'raw_packs.bin',mode='r',dtype=PACK,shape=(packs,))
    order = np.arange(packs,dtype=np.uint32)
    np.random.default_rng(np.random.SeedSequence([seed,epoch,2])).shuffle(order)
    kept = packs - packs % global_batch
    totals = {'sources':0, 'transitions':0}; dropped = {'sources':0, 'transitions':0}
    by_dim, drop_dim = Counter(), Counter()
    with open(temp/'packs.bin','wb') as f:
        for start in range(0,packs,65536):
            block = raw[order[start:start+65536]]
            f.write(block.tobytes())
            cut = min(max(kept-start,0),len(block))
            for values,target,dimensions in ((block[:cut],totals,by_dim),(block[cut:],dropped,drop_dim)):
                target['sources'] += int(values['count'].sum()); target['transitions'] += int(values['steps'].sum())
                for dim in source.meta['dimensions']:
                    dimensions[dim] += int(values['count'][values['dim']==dim].sum())
    del raw; (temp/'raw_packs.bin').unlink()
    meta = {'format':'source_epoch_plan_v1','epoch':epoch,'seed':seed,'source_identity':source.meta['identity_sha256'],
            'global_batch':global_batch,'packed_steps':packed_steps,'lookahead':lookahead,
            'planned_sources':entries,'planned_packs':packs,'kept_packs':kept,'dropped_packs':packs-kept,
            'used_sources':totals['sources'],'used_transitions':totals['transitions'],
            'dropped_sources':dropped['sources'],'dropped_transitions':dropped['transitions'],
            'used_sources_by_dimension':dict(by_dim),'dropped_sources_by_dimension':dict(drop_dim),
            'updates':kept//global_batch,
            'files':{name:sha256(temp/name) for name in ('entries.bin','packs.bin')}}
    meta['identity_sha256'] = json_hash(meta)
    write_json(temp/'plan.json',meta); os.rename(temp,output)
    return meta


class EpochPlan:
    def __init__(self,path,verify=False):
        self.path=Path(path); self.meta=json.loads((self.path/'plan.json').read_text())
        if self.meta['format']!='source_epoch_plan_v1': raise ValueError('Wrong plan format')
        if json_hash({k:v for k,v in self.meta.items() if k!='identity_sha256'})!=self.meta['identity_sha256']:
            raise ValueError('Plan metadata identity mismatch')
        if verify:
            for name,digest in self.meta['files'].items():
                if sha256(self.path/name)!=digest: raise ValueError('Plan checksum mismatch')
        self.packs=np.memmap(self.path/'packs.bin',mode='r',dtype=PACK,shape=(self.meta['planned_packs'],))
        self.entries=np.memmap(self.path/'entries.bin',mode='r',dtype=ENTRY,shape=(self.meta['planned_sources'],))

    def __getstate__(self): return {'path':self.path}
    def __setstate__(self,state): self.__init__(**state)
    def pack(self,i):
        p=self.packs[i]; return p,self.entries[int(p['offset']):int(p['offset'])+int(p['count'])]

    def batch_counts(self,update):
        b=self.meta['global_batch']; p=self.packs[update*b:(update+1)*b]
        return int(p['count'].sum()), int(p['steps'].sum())


class RankBatches:
    """Partition the SAME kept global plan. Never a per-rank drop_last."""
    def __init__(self,plan,packs_per_rank,rank,world,start=0):
        if plan.meta['global_batch'] != packs_per_rank*world or not 0<=rank<world:
            raise ValueError('World/batch differs from plan')
        if not 0<=start<=plan.meta['updates']: raise ValueError('Invalid resume cursor')
        self.plan,self.batch,self.rank,self.world,self.start=plan,packs_per_rank,rank,world,start
    def __len__(self): return self.plan.meta['updates']-self.start
    def __iter__(self):
        for u in range(self.start,self.plan.meta['updates']):
            first=u*self.batch*self.world+self.rank*self.batch
            yield list(range(first,first+self.batch))


def prepare(index_dir,output,config,global_batch):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    metas=[]
    for epoch in range(1,config['training']['epochs']+1):
        path=output/f'epoch_{epoch:03d}'
        if path.exists():
            meta=EpochPlan(path,verify=True).meta
            expected=(epoch,config['training']['seed'],global_batch,SourceIndex(index_dir).meta['identity_sha256'],
                      config['sampling']['packed_steps'],config['sampling']['lookahead'])
            if (meta['epoch'],meta['seed'],meta['global_batch'],meta['source_identity'],
                meta['packed_steps'],meta['lookahead'])!=expected:
                raise ValueError('Existing plan identity differs; choose a new output')
        else:
            meta=build_epoch(index_dir,path,epoch=epoch,seed=config['training']['seed'],global_batch=global_batch,
                             packed_steps=config['sampling']['packed_steps'],lookahead=config['sampling']['lookahead'])
        metas.append(meta)
    result={'format':'source_plan_set_v1','epochs':[m['identity_sha256'] for m in metas],
            'source_identity':metas[0]['source_identity'],'global_batch':global_batch,
            'total_transitions':sum(m['used_transitions'] for m in metas),
            'total_updates':sum(m['updates'] for m in metas)}
    result['identity_sha256']=json_hash(result);write_json(output/'plans.json',result)
    return result


def main():
    from .settings import load
    p=argparse.ArgumentParser();p.add_argument('--index',required=True);p.add_argument('--out',required=True)
    p.add_argument('--config',required=True);p.add_argument('--global-batch',type=int,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.index,a.out,load(a.config),a.global_batch)))

if __name__=='__main__':main()
