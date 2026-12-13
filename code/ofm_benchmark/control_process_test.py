"""Control-worker environment isolation. Requires NumPy, Python venv and POSIX."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
import venv

import numpy as np
from unittest.mock import patch

from . import control_sim


class IsolatedControl(unittest.TestCase):
    def test_offline_path(self):
        with tempfile.TemporaryDirectory() as td, patch.dict("os.environ", clear=True):
            self.assertIsNone(control_sim.control_python(Path(td)/"venv"))

    def test_episode_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, marker in (("venv", 4), ("control", 9)):
                env = root / name
                venv.EnvBuilder(with_pip=False, system_site_packages=False).create(env)
                py = env / "bin/python"
                site = Path(subprocess.check_output([py, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                                                     text=True).strip())
                # Share only the already installed NumPy package and its bundled DSOs;
                # the independent venv sites deliberately contain different markers.
                numpy_dir = Path(np.__file__).resolve().parent
                (site / "numpy").symlink_to(numpy_dir, target_is_directory=True)
                libs = numpy_dir.parent / "numpy.libs"
                if libs.is_dir():
                    (site / "numpy.libs").symlink_to(libs, target_is_directory=True)
                (site / "env_marker.py").write_text(f"value = {marker}\n")
                if name == "venv":
                    parent_site = site
            assets = root / "assets"
            folder = assets / "sources/workstation/lowdim_recovery_20261121/control18/code"
            folder.mkdir(parents=True)
            (folder / "control_spec.py").write_text(
                "from types import SimpleNamespace\nTASKS = [SimpleNamespace(backend='dmc', index=0)]\n")
            (folder / "simulators.py").write_text(textwrap.dedent("""\
                import os, sys, env_marker
                def dmc_env(index):
                    return Engine()
                class Engine:
                    def episode(self, row, seed):
                        assert env_marker.value == 9
                        assert 'torch' not in sys.modules
                        assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
                        assert not os.environ.get('LD_LIBRARY_PATH')
                        assert not os.environ.get('PYTHONPATH')
                        return (env_marker.value, seed, float(row[0]))
            """))
            program = textwrap.dedent("""\
                import json, os, sys
                from pathlib import Path
                import numpy as np
                import env_marker
                from ofm_benchmark import control_sim
                assert env_marker.value == 4
                python = control_sim.control_python(sys.prefix)
                results = []
                for count in [1,2]:
                    engine = control_sim.SimulatorProcess(python, Path(sys.argv[1]), 0, count)
                    try:
                        jobs = [(np.array([[1.5]]), [11,12]), (np.array([[2.25]]), [13])]
                        results.append([a.tolist() for a in engine.map(control_sim.episodes, jobs)])
                    finally:
                        engine.shutdown()
                print(json.dumps(results))
            """)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                                               str(parent_site)]),
                       LD_LIBRARY_PATH=str(root/"venv/lib"))
            env.pop("OFM_CONTROL_PYTHON", None)
            env.pop("OFM_CONTROL_LD_LIBRARY_PATH", None)
            out = subprocess.check_output([root/"venv/bin/python", "-c", program, str(assets)], env=env,
                                          text=True, timeout=60)
            expected = [[[[9.,11.,1.5],[9.,12.,1.5]]], [[[9.,13.,2.25]]]]
            self.assertEqual(json.loads(out), [expected,expected])


if __name__ == "__main__":
    unittest.main()
