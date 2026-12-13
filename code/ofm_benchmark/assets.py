"""Build and install the private OFM endpoint benchmark assets (stdlib only)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile

WS = Path("sources/workstation")
SYN = WS / "metabbo_benchmark_v2_20261106"
REAL = WS / "metabbo_realworld_20261106"
CONTROL = WS / "lowdim_recovery_20261121/control18/code"
VENDOR = Path("experiments/highdim_gpu/vendor")
HIGH = VENDOR / "random_am_portable"
NATIVE = Path("src/metaevobox/environment/problem/SOO")
PROTEIN = NATIVE / "PROTEIN_DOCKING/datafile"
HPO = Path("data/hpob/HPO-B-main")
MARKER = "ofm-asset-manifest.json"
KIND = "ofm-e1-benchmark-assets-v1"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(handle)


def hash_stream(handle):
    h = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def scoped_path(name):
    part = PurePosixPath(name)
    if part.is_absolute() or ".." in part.parts or not part.parts:
        raise ValueError(f"Invalid asset name: {name}")
    return Path(*part.parts)


def package_files(source):
    files = {}

    def add(path, dest=None):
        if not path.is_file():
            raise FileNotFoundError(path)
        files[(dest or path.relative_to(source)).as_posix()] = path

    def tree(relative, dest=None):
        folder = source / relative
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                add(path, (dest or relative) / path.relative_to(folder))

    for project, configs in [(SYN, ["continuous_current", "continuous_v2"]), (REAL, ["realworld"])]:
        module = project / "src/metabbo_benchmark"
        for name in ["__init__.py", "config.py", "problems.py"]:
            add(source / module / name)
        for name in configs:
            add(source / project / "configs" / (name + ".toml"))
        if project == REAL:
            add(source / module / "realworld_catalog.py")
        tree(module / "benchmarks")

        # The workstation migration kept Python sources but omitted the CEC text files.
        # Restore identical numeric assets from the archived high-dimensional source.
        for suite in ("cec2022", "cec2026"):
            ref = source / f"experiments/highdim_gpu/upstream/sources/classic/src/ccga_bbob/benchmarks/data/{suite}"
            for p in sorted(ref.glob("*.txt")):
                dest = module / "benchmarks/data" / suite / p.name
                if dest.as_posix() in files and digest(files[dest.as_posix()]) != digest(p):
                    raise ValueError(f"Inconsistent {dest}")
                add(p, dest)
            if (module / "benchmarks/data" / suite / ("M_12_D20.txt" if suite == "cec2022" else "M_29_D30.txt")).as_posix() not in files:
                raise FileNotFoundError(ref)

    for suite in ("hpob", "protein", "uav"):
        add(source / REAL / f"data/catalogs/{suite}.json")
    for name in ("PROTEIN_DOCKING/protein_docking.py", "PROTEIN_DOCKING/protein_docking_dataset.py", "UAV/uav_numpy.py"):
        add(source / REAL / NATIVE / name)
    add(source / REAL / "data/downloads/Model56.pkl")
    protein = json.loads((source / REAL / "data/catalogs/protein.json").read_text())["records"]
    selected = [r for r in protein if r["default_test"]]
    if len(selected) != 80:
        raise ValueError("Expected 80 Protein Docking targets")
    for row in selected:
        relative = PROTEIN / scoped_path(row["problem_id"])
        for filename in ["basis", "coor_init", "e", "eigval", "q", "r"]:
            p = source / "sources/233" / REAL.name / relative / filename
            add(p, REAL / relative / filename)
    for f in ["control_spec.py", "simulators.py", "brax_reductions.py", "ant_service.py", "objectives.py"]:
        add(source / CONTROL / f)
    for f in ["bbob.py", "build.py", "LICENSE.IOH"]:
        add(source / HIGH / "benchmark" / f)
    tree(HIGH / "benchmark/native")
    add(source / HIGH / "cec_problem.py")
    tree(HIGH / "cec_reference")
    for f in ["evaluator.py", "accel.hpp", "kernels.cu", "cec2013.cu", "rotation_cache.hpp", "build_bbob.py"]:
        add(source / VENDOR / "gpu" / f)
    return files


def write_entry(archive, name, stream, size):
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = 0o644
    archive.addfile(info, stream)


def pack(source, archive):
    if archive.exists():
        raise FileExistsError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    files = package_files(source)
    checks = {}
    with tempfile.TemporaryDirectory(dir=archive.parent, prefix=".ofm-pack-") as tmp:
        output = Path(tmp) / "bundle"
        with tarfile.open(output, "w:gz", compresslevel=1) as out:
            for name, path in sorted(files.items()):
                with path.open("rb") as inp:
                    checks[name] = hash_stream(inp)
                    inp.seek(0)
                    write_entry(out, name, inp, path.stat().st_size)
            rows = json.loads((source / REAL / "data/catalogs/hpob.json").read_text())["records"]
            wanted = {r["surrogate_file"]: r["surrogate_sha256"] for r in rows if r["default_test"]}
            if len(wanted) != 177:
                raise ValueError("Expected 177 HPO-B surrogates")
            original = source / REAL / "data/downloads/HPO-B-main.tar.gz"
            # Some snapshots are plain tar despite their suffix.
            with tarfile.open(original, "r:*") as hpob:
                for relative, expected in sorted(wanted.items()):
                    key = scoped_path(relative)
                    member = hpob.getmember(f"HPO-B-main/{key.as_posix()}")
                    if not member.isfile():
                        raise ValueError(member.name)
                    with hpob.extractfile(member) as stream:
                        data = stream.read()
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError(f"HPO-B source mismatch: {relative}")
                    name = (REAL / HPO / key).as_posix()
                    checks[name] = expected
                    write_entry(out, name, io.BytesIO(data), len(data))
            manifest = json.dumps({"kind": KIND, "sha256": checks}, sort_keys=True, indent=2).encode()
            write_entry(out, MARKER, io.BytesIO(manifest), len(manifest))
        os.link(output, archive)  # Publish without replacing an existing transfer.
    print(f"{archive.stat().st_size:,} bytes, {len(checks)} files, SHA-256 {digest(archive)}", flush=True)


def unpack(archive, out, *, cxx_build=True):
    if out.exists():
        raise FileExistsError(f"Choose a new destination: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".ofm-install-") as temp:
        stage = Path(temp) / "assets"
        stage.mkdir()
        # Stream the compressed file once. Only regular, unique relative files are valid.
        observed = {}
        with tarfile.open(archive, "r|*") as bundle:
            for entry in bundle:
                name = scoped_path(entry.name)
                path = stage / name
                if not entry.isfile():
                    raise ValueError(f"Non-file member: {entry.name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                with path.open("xb") as f, bundle.extractfile(entry) as inp:
                    for block in iter(lambda: inp.read(1024 * 1024), b""):
                        f.write(block)
                        h.update(block)
                if name.as_posix() != MARKER:
                    observed[name.as_posix()] = h.hexdigest()
        manifest = json.loads((stage / MARKER).read_text())
        if manifest.get("kind") != KIND or manifest.get("sha256") != observed:
            raise ValueError("Files differ from the bundle manifest")
        if cxx_build:
            import sys
            subprocess.run([sys.executable, str(stage / HIGH / "benchmark/build.py")],
                           env=dict(os.environ, TMPDIR=temp), check=True)
        stage.rename(out)
    print(f"Installed {len(observed):,} files at {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    export = subs.add_parser("pack")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--archive", type=Path, required=True)
    install = subs.add_parser("unpack")
    install.add_argument("--archive", type=Path, required=True)
    install.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.source.resolve(), args.archive.resolve())
    else:
        unpack(args.archive.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
