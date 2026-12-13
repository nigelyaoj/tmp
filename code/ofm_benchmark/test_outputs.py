"""Metadata regressions independent of the large checkpoint/benchmark assets."""
import csv
import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from .catalog import GROUP_COUNTS, STAGES, cases, load
from .compare import compare, TABLES
from . import summary
from .runner import LABELS, batches, result_path, write_json


class Endpoints(unittest.TestCase):
    def test_catalog(self):
        groups=load()
        self.assertEqual(tuple(sum(g['stage']==s for g in groups) for s in STAGES), GROUP_COUNTS)
        for group in groups:
            self.assertEqual(len(set(group["seeds"])), 20)
        high = list(cases(groups,"highdim"))
        self.assertEqual(sum(r['budget'] for g in high for r in g if r['suite']=='bbob'),456000000)

    def test_export_and_archive_join(self):
        # Use one real case identity; fabricated scores exercise IO only.
        case=next(group for group in cases(load(),"synthetic") if group[0]['suite']=='bbob')[0]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            plan = dict(lanes=dict.fromkeys(STAGES,4),code={},seeds_sha256="seeds",assets_manifest_sha256="assets",
                        checkpoints={k:dict(sha256=k) for k in LABELS})
            write_json(root/"plan.json",plan)
            group = next(g for _,g in batches(plan,"synthetic") if g[0]==case)
            ident=next(i for i,g in batches(plan,"synthetic") if g[0]==case)
            for label in LABELS:
                rows=[dict(**c, checkpoint_id=label, FE=c['budget'], best_raw=3.,initial_sha256='x',optimum=1.)
                      for c in group]
                write_json(result_path(root,'synthetic',label,ident),dict(rows=rows))
            with redirect_stdout(io.StringIO()):
                summary.export(root)
            dest=root/"all_summaries"
            with (dest/LABELS[1]/"per_run.csv").open() as src:
                self.assertEqual([float(r["final_regret"]) for r in csv.DictReader(src)],[2.]*4)
            self.assertFalse(json.loads((dest/LABELS[0]/"complete.json").read_text())["complete"])
            for source in TABLES.values():
                ref=root/source
                ref.parent.mkdir(parents=True,exist_ok=True)
                ref.write_text("suite,function,dimension,instance,repeat,seed,FE,method,best_raw\n")
            with (root/TABLES["lowdim"]).open("a") as f:
                for c in group:
                    f.write(f"bbob,{c['function']},{c['dimension']},1,{c['repeat']},{c['seed']},{c['budget']},SHADE,5\n")
                f.write(f"bbob,{case['function']},{case['dimension']},1,0,0,10000,other,7\n")
            with redirect_stdout(io.StringIO()):
                counts=compare(root,root/"joined",dest)
            self.assertEqual(counts["lowdim","SHADE"]["rl_e1"],4)
            self.assertEqual(counts["lowdim","other"]["different_seed_or_FE"],1)
            with gzip.open(root/"joined/paired_endpoints.csv.gz","rt") as f:
                self.assertEqual(len(list(csv.DictReader(f))),8)
            with self.assertRaises(RuntimeError):
                summary.export(root,"synthetic")


if __name__=="__main__":
    unittest.main()
