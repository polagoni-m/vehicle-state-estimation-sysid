"""Log files: compressed .npz with a JSON 'meta' entry."""

import json
import os

import numpy as np


def save_log(path, log, float32=False):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrays = {}
    for k, v in log.items():
        if k == 'meta':
            continue
        a = np.asarray(v)
        if float32 and a.dtype == np.float64 and k != 't':
            a = a.astype(np.float32)
        arrays[k] = a
    arrays['meta'] = np.array(json.dumps(log.get('meta', {}), default=float))
    np.savez_compressed(path, **arrays)


def load_log(path):
    with np.load(path, allow_pickle=False) as z:
        out = {k: (z[k].astype(np.float64) if z[k].dtype == np.float32 else z[k])
               for k in z.files if k != 'meta'}
        out['meta'] = json.loads(str(z['meta']))
    return out
