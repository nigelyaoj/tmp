"""Exact-order BBOB affine batches and FP64 CEC2013 on CUDA."""
from __future__ import annotations

import ctypes as C
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
BATCH_SIZE = 256
P = C.c_void_p
I = C.c_int
Z = C.c_size_t
CALLBACK = C.CFUNCTYPE(I, P, P, P, P, P, I, I)


def bind(lib, name, args, result=I):
    f = getattr(lib, name)
    f.argtypes, f.restype = args, result
    return f


def address(array):
    return P(array.ctypes.data)


class Device:
    def __init__(self, index):
        self.lib = C.CDLL(str(BUILD / "libsoea_cuda.so"))
        self.device = bind(self.lib, "soea_device", [I])
        self.error = bind(self.lib, "soea_error", [I], C.c_char_p)
        self.alloc = bind(self.lib, "soea_alloc", [C.POINTER(P), Z])
        self.free = bind(self.lib, "soea_free", [P])
        self.upload = bind(self.lib, "soea_upload", [P, P, Z])
        self.download = bind(self.lib, "soea_download", [P, P, Z])
        self.affine = bind(self.lib, "soea_affine", [P]*4+[I, I])
        self.rotation = bind(self.lib, "soea_rotation", [P,P,I])
        self.cec = bind(self.lib, "soea_cec", [P]*11+[I, I, I])
        self.check(self.device(index))
        self.storage = {}
        self.matrices = {}
        self.problem_data = []
        self.error_callback = None
        self.callback = CALLBACK(self.multiply)
        self.affine_calls = 0
        self.rotations_constructed = 0

    def check(self, status):
        if status:
            raise RuntimeError(self.error(status).decode())

    def allocate(self, size):
        ptr = P()
        self.check(self.alloc(C.byref(ptr), size))
        return ptr

    def buffer(self, key, size):
        ptr, capacity = self.storage.get(key, (None, 0))
        if capacity < size:
            if ptr:
                self.check(self.free(ptr))
            ptr = self.allocate(size)
            self.storage[key] = (ptr, size)
        return ptr

    def constant(self, array):
        array = np.ascontiguousarray(array)
        ptr = self.allocate(array.nbytes)
        self.problem_data.append(ptr)
        self.check(self.upload(ptr, address(array), array.nbytes))
        return ptr

    def multiply(self, key, matrix, x, b, output, d, n):
        try:
            if n == -1:
                size=d*d*8
                rot=self.allocate(size)
                try:
                    dots=self.buffer("dots",d*8)
                    self.check(self.upload(rot,x,size))
                    self.check(self.rotation(rot,dots,d))
                    self.check(self.download(output,rot,size))
                    self.rotations_constructed += 1
                finally:
                    self.check(self.free(rot))
                return 0
            if d == n == 0:
                ptr = self.matrices.pop(key, None)
                if ptr:
                    self.check(self.free(ptr))
                return 0
            if key not in self.matrices:
                if not matrix:
                    return 1
                ptr = self.allocate(d*d*8)
                self.matrices[key] = ptr
                self.check(self.upload(ptr, matrix, d*d*8))
            for first in range(0, n, BATCH_SIZE):
                count = min(BATCH_SIZE, n-first)
                bytes_ = count*d*8
                offset = first*d*8
                dx, dy = (self.buffer(k, bytes_) for k in ("x", "y"))
                self.check(self.upload(dx, x+offset, bytes_))
                db = None
                if b:
                    db = self.buffer("bias", bytes_)
                    self.check(self.upload(db, b+offset, bytes_))
                self.check(self.affine(self.matrices[key], dx, db, dy, d, count))
                self.check(self.download(output+offset, dy, bytes_))
                self.affine_calls += 1
            return 0
        except Exception as exc:
            self.error_callback = exc
            return -1

    def close(self):
        for ptr in [*self.matrices.values(), *self.problem_data, *(p for p, _ in self.storage.values())]:
            self.check(self.free(ptr))
        self.storage.clear()
        self.matrices.clear()
        self.problem_data.clear()


CPU_BBOB = {1, 2, 3, 4, 5, 8, 20}


def auto_threshold(suite, fid, d):
    p = ROOT / "policy.json"
    if p.is_file():
        policy = json.loads(p.read_text())
        value = policy.get(f"{suite}/{fid}/{d}")
        if value is not None:
            return value
    if suite == "bbob":
        return {500: 100, 1000: 32, 5000: 8}.get(d, 256)
    return 100


class BBOB:
    def __init__(self, fid, d, instance, device, mode):
        self.lib = C.CDLL(str(BUILD / "bbob/libbbob_gpu.so"))
        self.error = bind(self.lib, "bbob_last_error", [], C.c_char_p)
        self.create = bind(self.lib, "bbob_create_accel", [I, I, I, CALLBACK], P)
        self.destroy = bind(self.lib, "bbob_destroy", [P], None)
        self.run = bind(self.lib, "bbob_eval_accel", [P,P,Z,P,CALLBACK])
        fopt = bind(self.lib, "bbob_fopt", [P], C.c_double)
        xopt = bind(self.lib, "bbob_xopt", [P,P], None)
        self.function_id, self.dimension, self.instance_id = fid, d, instance
        self.suite = "bbob"
        self.lower_bounds, self.upper_bounds = np.full(d,-5.), np.full(d,5.)
        self.null = CALLBACK()
        self.gpu = Device(device) if fid not in CPU_BBOB and mode != "cpu" else None
        self.threshold = auto_threshold("bbob", fid, d) if mode == "auto" else 1
        cb = self.gpu.callback if self.gpu else self.null
        self.handle = self.create(fid, instance, d, cb)
        if not self.handle:
            problem = self.error().decode()
            callback_error = self.gpu.error_callback if self.gpu else None
            self.close()
            raise RuntimeError(problem) from callback_error
        self.optimum = fopt(self.handle)
        self.xopt = np.empty(d)
        xopt(self.handle,address(self.xopt))
        self.reset()

    def eval_many_cpu(self, points):
        return self._evaluate(points, force_cpu=True)

    def eval_many(self, points):
        return self._evaluate(points, force_cpu=False)

    def _evaluate(self, points, force_cpu):
        x = points_array(points,self.dimension)
        y = np.empty(len(x))
        use_gpu = bool(self.gpu and not force_cpu and len(x)>=self.threshold)
        for first in range(0,len(x),BATCH_SIZE):
            last = min(first+BATCH_SIZE,len(x))
            cb = self.gpu.callback if use_gpu else self.null
            before = self.gpu.affine_calls if use_gpu else 0
            rc = self.run(self.handle,address(x[first:last]),last-first,address(y[first:last]),cb)
            if rc:
                raise RuntimeError(self.error().decode()) from (self.gpu.error_callback if self.gpu else None)
            gpu_batch = use_gpu and self.gpu.affine_calls>before
            self.gpu_fe += (last-first) if gpu_batch else 0
            self.evaluations += last-first
        return y

    def __call__(self,x):
        return float(self.eval_many(np.asarray(x)[None,:])[0])

    def eval(self,x):
        points=np.asarray(x)
        return self(points) if points.ndim==1 else self.eval_many(points)

    def reset(self):
        self.evaluations = self.gpu_fe = 0

    def close(self):
        if self.handle:
            self.destroy(self.handle)
            self.handle = None
        if self.gpu:
            self.gpu.close()
            self.gpu = None


def points_array(points, dimension):
    x = np.ascontiguousarray(points,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=dimension or not np.isfinite(x).all():
        raise ValueError(f"Expected finite (n, {dimension}) points")
    return x


def cec_constants(f, fid):
    groups = []

    def add(indices, shift, kind, flags, weight=1., matrix=None):
        groups.append((indices, shift, kind, flags, weight, matrix))

    if fid in (1,2,3,12,15):
        kind={1:0,2:1,3:2,12:5,15:3}[fid]
        flags={1:1,2:7,3:7,12:0,15:3}[fid]
        add(np.arange(f.dim),f.Ovector,kind,flags)
    else:
        kind={4:0,5:1,6:2,7:3,8:0,9:1,10:2,11:3,13:3,14:3}[fid]
        flags=1 if kind==0 else (7 if kind in (1,2) else 3)
        offset=0
        for i, size in enumerate(f.s):
            n=int(size)
            start=offset-(5*i if fid in (13,14) else 0)
            ids=f.Pvector[start:start+n]
            shift=f.OvectorVec[i] if fid==14 else f.Ovector[ids]
            add(ids,shift,kind,flags,float(f.w[i]),getattr(f,f"r{n}"))
            offset += n
        if fid in (4,5,6,7) and offset<f.dim:
            ids=f.Pvector[offset:]
            add(ids,f.Ovector[ids],4 if fid==7 else kind,0 if fid==7 else flags)
    k=len(groups)
    indices=np.zeros((k,1024),np.int32)
    shifts=np.zeros((k,1024),np.float64)
    sizes,kinds,flags,offsets,weights,matrices=[],[],[],[],[],[]
    size=0
    for i,(ids, shift, kind, flag, weight, matrix) in enumerate(groups):
        n=len(ids)
        indices[i,:n],shifts[i,:n]=ids,shift
        sizes.append(n)
        kinds.append(kind)
        flags.append(flag)
        weights.append(weight)
        offsets.append(size if matrix is not None else -1)
        if matrix is not None:
            matrices.append(matrix.reshape(-1))
            size+=n*n
    return k, [indices,shifts,np.concatenate(matrices) if matrices else np.zeros(1),
               *(np.asarray(x,np.int32) for x in (offsets,sizes,kinds,flags)),np.asarray(weights)]


class CEC2013:
    def __init__(self, reference, device, mode):
        self.reference=reference
        self.gpu=Device(device)
        self.k, constants=cec_constants(reference._problem,reference.function_id)
        self.constants=[self.gpu.constant(x) for x in constants]
        self.threshold=auto_threshold("cec2013-lsgo", reference.function_id, reference.dimension) if mode=="auto" else 1
        self.reset()

    def __getattr__(self,name):
        return getattr(self.reference,name)

    def eval_many(self, points):
        x=points_array(points,self.dimension)
        n=len(x)
        if not n:
            return np.empty(0)
        if n<self.threshold:
            values=self.reference.eval_many(x)
            self.evaluations+=n
            return values
        values=np.empty(n)
        for first in range(0,n,BATCH_SIZE):
            last=min(first+BATCH_SIZE,n)
            tile=x[first:last]
            m=len(tile)
            dx=self.gpu.buffer("x",tile.nbytes)
            dw=self.gpu.buffer("work",m*self.k*8)
            dy=self.gpu.buffer("y",m*8)
            self.gpu.check(self.gpu.upload(dx,address(tile),tile.nbytes))
            self.gpu.check(self.gpu.cec(dx,*self.constants,dw,dy,self.dimension,self.k,m))
            self.gpu.check(self.gpu.download(address(values[first:last]),dy,m*8))
        if not np.isfinite(values).all():
            raise FloatingPointError("CEC2013 CUDA returned a nonfinite value")
        self.evaluations+=n
        self.gpu_fe+=n
        return values

    def __call__(self,x):
        return float(self.eval_many(np.asarray(x)[None,:])[0])

    def eval(self,x):
        points=np.asarray(x)
        return self(points) if points.ndim==1 else self.eval_many(points)

    def reset(self):
        self.reference.reset()
        self.evaluations=self.gpu_fe=0

    def close(self):
        self.gpu.close()
        self.reference.close()
