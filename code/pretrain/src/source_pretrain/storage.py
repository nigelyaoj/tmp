"""Optional immutable TAR byte-offset index; payload SHA remains authoritative.

Scan each archive's headers ONCE during preparation, never once per random
training read. SQLite and mmap avoid retaining 20M Python member objects.
"""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import numpy as np
from .common import sha256,json_hash,write_json
from .index import SourceIndex,safe_relative

LOCATION=np.dtype([('offset','<u8'),('size','<u8')])

def build(index_dir,data_root):
    index_dir=Path(index_dir);source=SourceIndex(index_dir)
    destination=index_dir/'storage';
    if destination.exists():raise FileExistsError('Never overwrite a published storage index')
    temporary=Path(tempfile.mkdtemp(prefix='storage.building-',dir=index_dir))
    db=sqlite3.connect(temporary/'requests.sqlite')
    db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF');db.execute('PRAGMA cache_size=-32768')
    db.execute('CREATE TABLE requests(path TEXT,member TEXT,source INTEGER,PRIMARY KEY(path,member)) WITHOUT ROWID')
    locations=np.memmap(temporary/'locations.bin',mode='w+',dtype=LOCATION,shape=(len(source),));locations[:]=0
    requested=found=archives=0
    try:
        for i in range(len(source)):
            row=source.record(i)
            if row['storage_member']:
                if not row['path'].endswith('.tar'):raise ValueError('Use an uncompressed TAR')
                db.execute('INSERT INTO requests VALUES(?,?,?)',(row['path'],row['storage_member'],i));requested+=1
            if i%10000==0:db.commit()
        db.commit()
        for (relative,) in db.execute('SELECT DISTINCT path FROM requests'):
            path=Path(data_root)/safe_relative(relative);archives+=1
            with tarfile.open(path,'r:') as archive:
                for member in archive:
                    match=db.execute('SELECT source FROM requests WHERE path=? AND member=?',(relative,member.name)).fetchone()
                    if match:
                        i=match[0]
                        if not member.isfile() or member.size<=0 or locations[i]['size']:
                            raise ValueError('Duplicate/nonregular/empty requested TAR member')
                        locations[i]=(member.offset_data,member.size);found+=1
                    # tarfile otherwise retains every TarInfo even in r: mode.
                    archive.members.clear()
        if found!=requested:raise ValueError(f'Missing TAR members: requested {requested}, found {found}')
        locations.flush();del locations;db.close();db=None
        (temporary/'requests.sqlite').unlink()
        meta={'format':'source_storage_offsets_v1','source_identity':source.meta['identity_sha256'],
              'runs':len(source),'tar_payloads':found,'archives':archives,'locations_sha256':sha256(temporary/'locations.bin')}
        meta['identity_sha256']=json_hash(meta);write_json(temporary/'storage.json',meta)
        os.rename(temporary,destination);return meta
    finally:
        if db is not None:db.close()

def load(index_dir,source_meta,verify=False):
    directory=Path(index_dir)/'storage'
    if not directory.exists():return None
    meta=json.loads((directory/'storage.json').read_text())
    if (meta.get('format')!='source_storage_offsets_v1' or meta['source_identity']!=source_meta['identity_sha256']
        or meta['runs']!=source_meta['runs'] or json_hash({k:v for k,v in meta.items() if k!='identity_sha256'})!=meta['identity_sha256']):
        raise ValueError('Storage index identity mismatch')
    if verify and sha256(directory/'locations.bin')!=meta['locations_sha256']:raise ValueError('Corrupt storage offset index')
    return np.memmap(directory/'locations.bin',mode='r',dtype=LOCATION,shape=(meta['runs'],))

def main():
    p=argparse.ArgumentParser();p.add_argument('--index',required=True);p.add_argument('--data-root',required=True);a=p.parse_args()
    print(json.dumps(build(a.index,a.data_root),indent=2))

if __name__=='__main__':main()
