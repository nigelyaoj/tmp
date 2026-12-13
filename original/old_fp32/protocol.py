import numpy as np
from partition import validate
def canonical(labels):
    labels=np.asarray(labels);validate(labels,cap=100)
    groups=sorted(tuple(np.flatnonzero(labels==g)) for g in np.unique(labels))
    out=np.empty(len(labels),np.int64)
    for g,indices in enumerate(groups):out[list(indices)]=g
    return out
