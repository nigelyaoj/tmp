"""Export local training metrics and closed-loop results to CSV."""
import argparse
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path


def scalars(value,prefix,output=None):
    output={} if output is None else output
    if isinstance(value,dict):
        for k,v in value.items():
            if any(s in k.lower() for s in ('password','secret','api_key','credential','access_token','auth_token')):continue
            scalars(v,prefix+'/'+k,output)
    elif isinstance(value,list) and len(value)<=100:
        for i,v in enumerate(value):scalars(v,prefix+'/'+str(i),output)
    elif isinstance(value,(bool,int,float)):
        if math.isfinite(value):output[prefix]=value
        else:output[prefix+'/nonfinite']=1
    return output


def records(path, offset=0, end=None):
    if not path.exists():
        return
    with path.open('rb') as stream:
        stream.seek(0, 2)
        if stream.tell() < offset:
            raise RuntimeError('Event journal truncated before requested offset')
        stream.seek(offset)
        while end is None or stream.tell() < end:
            line = stream.readline()
            if not line.endswith(b'\n') or (end is not None and stream.tell() > end):
                break
            yield stream.tell(), json.loads(line)


def export(out,destination):
    out=Path(out);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    journal = out / 'events.jsonl'
    # Read the same prefix in all three passes when the trainer is still appending.
    size = journal.stat().st_size if journal.exists() else 0
    common=['event_id','kind','global_step','source_epoch','wall_time','attempt']
    # Retain the raw journal; paper CSV excludes work rewound by a later resume
    # and keeps the latest repeated metric event at a given update/milestone.
    rewinds=[(r['event_id'],r['resume_from_step']) for _,r in records(journal, end=size) if r['kind']=='resume']
    def valid(row):
        return not any(row['event_id']<event and row['global_step']>step for event,step in rewinds)
    def key(row):return row['kind'],row['global_step'],row.get('milestone')
    latest={key(r):r['event_id'] for _,r in records(journal, end=size) if valid(r)}
    fields={'metrics':common+['metric','value'],
        'closed_loop_cases':common+['uid','dimension','start_generation','history_at_start','steps','initial_best',
            'final_best','teacher_final_best','improvement','beats_teacher','acceptance_fraction','boundary_repair_fraction',
            'final_population_scale','previous_final_best','ratio_to_previous','log10_ratio_to_previous'],
        'closed_loop_curves':common+['uid','dimension','start_generation','generation','candidate_fes','best_fitness']}
    with ExitStack() as stack:
        writers={name:csv.DictWriter(stack.enter_context((destination/(name+'.csv')).open('w')),fieldnames=keys)
                 for name,keys in fields.items()}
        for writer in writers.values():writer.writeheader()
        for _,row in records(journal, end=size):
            if not valid(row) or latest[key(row)]!=row['event_id']:continue
            base={k:row.get(k,0) for k in common}
            for k,v in scalars({k:v for k,v in row.items() if k!='results'},'').items():
                writers['metrics'].writerow({**base,'metric':k.lstrip('/'),'value':v})
            for r in row.get('results',[]):
                writers['closed_loop_cases'].writerow({**base,**{k:v for k,v in r.items() if k!='curve'}})
                for point in r['curve']:
                    writers['closed_loop_curves'].writerow({**base,'uid':r['uid'],'dimension':r['dimension'],
                                                           'start_generation':r['start_generation'],**point})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['export'])
    parser.add_argument('--out', type=Path, required=True, help='Training output containing events.jsonl')
    parser.add_argument('--destination', type=Path, required=True, help='Directory for CSV files')
    args = parser.parse_args()
    export(args.out, args.destination)


if __name__ == '__main__':
    main()
