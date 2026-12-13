"""Stream canonical train.json into an immutable, memory-mapped source index.

Only one JSON record is decoded at a time. Duplicate detection uses an on-disk
SQLite primary key; readers do not instantiate a 20-million-object manifest.
Each node can relocate the dataset root without changing source identity.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import tempfile
import numpy as np
from .common import sha256, json_hash, write_json

ROW = np.dtype([('pid', '<u4'), ('dim', '<u2'), ('instance', '<u2'), ('repeat', '<u2'),
                ('protocol', '<u2'), ('recipe', 'S20'), ('problem_hash', 'S64'),
                ('payload_hash', 'S64'), ('path_offset', '<u8'), ('path_length', '<u4'),
                ('member_offset', '<u8'), ('member_length', '<u4')])


class JSONStream:
    def __init__(self, stream):
        self.stream, self.buffer, self.pos, self.eof = stream, '', 0, False
        self.decoder = json.JSONDecoder()

    def fill(self):
        self.buffer = self.buffer[self.pos:]; self.pos = 0
        chunk = self.stream.read(1 << 20)
        self.eof = not chunk
        self.buffer += chunk
        if len(self.buffer) > 16 << 20:
            raise ValueError('A manifest record exceeds the bounded 16 MiB parser limit')

    def peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos].isspace(): self.pos += 1
            if self.pos < len(self.buffer): return self.buffer[self.pos]
            if self.eof: return ''
            self.fill()

    def take(self, expected):
        if self.peek() != expected: raise ValueError('Malformed manifest JSON; expected ' + expected)
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
                # Numbers at a buffer boundary may have more digits in the next chunk.
                if end == len(self.buffer) and not self.eof:
                    self.fill(); continue
                self.pos = end
                return value
            except json.JSONDecodeError:
                if self.eof: raise
                self.fill()


def manifest_items(path):
    with open(path, encoding='utf-8') as stream:
        p = JSONStream(stream); p.take('{'); seen = set()
        while p.peek() != '}':
            key = p.value()
            if key in seen: raise ValueError('Duplicate manifest key: ' + str(key))
            seen.add(key); p.take(':')
            if key == 'runs':
                p.take('[')
                while p.peek() != ']':
                    yield 'run', p.value()
                    if p.peek() == ']': break
                    p.take(',')
                p.take(']')
            else:
                yield key, p.value()
            if p.peek() == '}': break
            p.take(',')
        p.take('}')
        if p.peek(): raise ValueError('Trailing manifest content')
        if 'runs' not in seen: raise ValueError('Missing runs array')


def safe_relative(path, root=None):
    p = PurePosixPath(path)
    if p.is_absolute():
        if not root: raise ValueError('Absolute paths require path_root before runs')
        p = p.relative_to(PurePosixPath(root))
    if not p.parts or any(x == '..' for x in p.parts):
        raise ValueError('Path escapes dataset root')
    return str(p)


def validate_hash(value, length=64):
    if not isinstance(value, str) or len(value) != length or any(x not in '0123456789abcdef' for x in value):
        raise ValueError('Missing or invalid identity hash')
    return value


def build(manifest, output, *, dimensions, repeats=10, instance=1, population=100,
          transitions=99, expected_runs=None):
    output = Path(output)
    if output.exists(): raise FileExistsError('Index output already exists; never overwrite an index')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + '.building-', dir=output.parent))
    meta, count, counts = {}, 0, Counter()
    protocols, allowed, seen_overrides = [], {}, set()
    con = sqlite3.connect(temporary / 'uniqueness.sqlite')
    con.execute('PRAGMA journal_mode=OFF'); con.execute('PRAGMA synchronous=OFF')
    con.execute('PRAGMA cache_size=-32768')
    con.execute('CREATE TABLE keys(pid INTEGER,dim INTEGER,inst INTEGER,rep INTEGER,PRIMARY KEY(pid,dim,inst,rep)) WITHOUT ROWID')
    dim_files = {d: open(temporary / f'dim_{d}.bin', 'wb') for d in dimensions}
    try:
        with open(temporary/'rows.bin', 'wb') as rows, open(temporary/'strings.bin', 'wb') as strings:
            for key, r in manifest_items(manifest):
                if key != 'run':
                    meta[key] = r
                    if count and key in ('protocol_sha256', 'protocol_overrides', 'path_root'):
                        raise ValueError('Identity metadata must precede runs')
                    continue
                if not count:
                    if meta.get('format') != 'bbob_history_manifest_v2_multi_teacher' or meta.get('partial', True):
                        raise ValueError('Use the complete canonical manifest, not a partial export')
                    if meta.get('tasks_failed', 0) or meta.get('tasks_skipped', 0):
                        raise ValueError('Manifest still contains failed/skipped tasks')
                    parent = validate_hash(meta['protocol_sha256']); protocols.append(parent)
                    for rule in meta.get('protocol_overrides', []):
                        if rule['parent_protocol_sha256'] != parent: raise ValueError('Wrong override parent')
                        child = validate_hash(rule['protocol_sha256'])
                        if child not in protocols: protocols.append(child)
                        for repeat in rule['repeat_ids']:
                            identity = (rule['problem_id'], rule['dimension'], rule['instance'], repeat)
                            if identity in allowed: raise ValueError('Overlapping protocol overrides')
                            allowed[identity] = child
                pid, dim, inst, repeat = (int(r[k]) for k in ('function_id', 'dim', 'instance_id', 'repeat_id'))
                identity = pid, dim, inst, repeat
                if not 0 <= pid < 2**32 or dim not in dimensions or inst != instance or not 0 <= repeat < repeats:
                    raise ValueError('Unexpected source identity: ' + str(identity))
                if r['generations'] != transitions or r['population_size'] != population or r['teacher_name'] != 'v10_gaussian':
                    raise ValueError('Unexpected trajectory contract')
                protocol = r.get('protocol_sha256', protocols[0])
                if protocol != allowed.get(identity, protocols[0]):
                    raise ValueError('Protocol mismatch/out-of-scope exception: ' + str(identity))
                if identity in allowed: seen_overrides.add(identity)
                con.execute('INSERT INTO keys VALUES(?,?,?,?)', identity)
                path = safe_relative(r['path'], meta.get('path_root'))
                member = safe_relative(r['storage_member']) if r.get('storage_member') else ''
                fields = []
                for text in (path, member):
                    b = text.encode(); fields.extend((strings.tell(), len(b))); strings.write(b)
                row = np.array([(pid, dim, inst, repeat, protocols.index(protocol),
                    validate_hash(r['recipe_id'], 20).encode(), validate_hash(r['problem_hash']).encode(),
                    validate_hash(r['payload_sha256']).encode(), *fields)], dtype=ROW)
                rows.write(row.tobytes()); dim_files[dim].write(np.uint32(count).tobytes())
                counts[dim] += 1; count += 1
                if count % 10000 == 0: con.commit()
        if count != meta['num_runs'] or (expected_runs is not None and count != expected_runs):
            raise ValueError('Source count mismatch')
        # Some canonical exporters sort keys, placing these fields after runs.
        if meta.get('tasks_failed',0) or meta.get('tasks_skipped',0) or meta.get('partial',True):
            raise ValueError('Canonical manifest is incomplete or contains failed/skipped tasks')
        if seen_overrides != set(allowed): raise ValueError('Incomplete scoped repair in canonical manifest')
        incomplete = con.execute('SELECT pid FROM keys GROUP BY pid HAVING COUNT(*) != ? LIMIT 1',
                                 (len(dimensions)*repeats,)).fetchone()
        if incomplete or not count: raise ValueError('A problem lacks the full dimension/repeat grid')
        con.commit(); con.close(); con = None
        for f in dim_files.values(): f.close()
        (temporary/'uniqueness.sqlite').unlink()
        hashes = {p.name: sha256(p) for p in sorted(temporary.iterdir()) if p.is_file()}
        metadata = {'format':'source_index_v1','runs':count,'population_size':population,'transitions':transitions,
                    'dimensions':list(dimensions),'dimension_counts':dict(counts),'repeats':repeats,'instance':instance,
                    'protocols':protocols,'protocol_overrides':meta.get('protocol_overrides', []),
                    'manifest_sha256':sha256(manifest), 'files':hashes, 'row_itemsize':ROW.itemsize,
                    'dataset_revision':meta.get('dataset_revision')}
        # Root-independent identity: absolute source manifest paths may change.
        metadata['identity_sha256'] = json_hash({k:v for k,v in metadata.items() if k != 'manifest_sha256'})
        write_json(temporary/'index.json', metadata)
        os.rename(temporary, output)
        return metadata
    finally:
        if con is not None: con.close()
        for f in dim_files.values(): f.close()


class SourceIndex:
    def __init__(self, directory, data_root=None, verify=False):
        self.directory = Path(directory); self.root = Path(data_root) if data_root else None
        self.meta = json.loads((self.directory/'index.json').read_text())
        if self.meta['format'] != 'source_index_v1' or self.meta['row_itemsize'] != ROW.itemsize:
            raise ValueError('Unsupported source index')
        identity = json_hash({k:v for k,v in self.meta.items() if k not in ('manifest_sha256','identity_sha256')})
        if identity != self.meta['identity_sha256']: raise ValueError('Index metadata identity mismatch')
        if verify:
            for name, value in self.meta['files'].items():
                if sha256(self.directory/name) != value: raise ValueError('Corrupt index: '+name)
        self.rows = np.memmap(self.directory/'rows.bin', mode='r', dtype=ROW, shape=(self.meta['runs'],))
        self.strings = None

    def __len__(self): return self.meta['runs']

    def __getstate__(self):
        return dict(directory=self.directory, data_root=self.root)

    def __setstate__(self, state): self.__init__(**state)

    def record(self, i):
        row = self.rows[int(i)]
        if self.strings is None: self.strings = os.open(self.directory/'strings.bin', os.O_RDONLY)
        def text(name):
            return os.pread(self.strings, int(row[name+'_length']), int(row[name+'_offset'])).decode()
        path, member = text('path'), text('member')
        return dict(path=str(self.root/path) if self.root else path, storage_member=member,
                    function_id=int(row['pid']), dim=int(row['dim']), instance_id=int(row['instance']),
                    repeat_id=int(row['repeat']), recipe_id=row['recipe'].decode(),
                    problem_hash=row['problem_hash'].decode(), payload_sha256=row['payload_hash'].decode(),
                    protocol_sha256=self.meta['protocols'][int(row['protocol'])])

    def close(self, _close_fd=os.close):
        # Retain the closer during interpreter shutdown, when os can be cleared.
        fd = getattr(self, 'strings', None)
        if fd is not None:
            self.strings = None
            _close_fd(fd)

    def __del__(self):
        self.close()


def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True)
    p.add_argument('--expected-runs',type=int,required=True)
    p.add_argument('--dimensions',default='10,20,30,40,50,60,70,80,90,100')
    a=p.parse_args(); print(json.dumps(build(a.manifest,a.out,dimensions=list(map(int,a.dimensions.split(','))),expected_runs=a.expected_runs)))

if __name__ == '__main__': main()
