"""JSON, CSV, configuration, and summary helpers for support experiments."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    t.replace(p)


def save_config(path, data):
    data = json.loads(json.dumps(data))
    p = Path(path)
    if p.exists():
        if json.loads(p.read_text(encoding='utf-8')) != data:
            raise RuntimeError('Experiment configuration differs: '+str(p))
    else:
        write_json(p, data)


def csv_write(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def describe(values):
    x = np.asarray(values, dtype=float)
    assert len(x) and np.isfinite(x).all()
    return dict(n=len(x), mean=float(x.mean()), minimum=float(x.min()), maximum=float(x.max()),
                positive=int((x>1e-12).sum()), negative=int((x< -1e-12).sum()),
                zero=int((np.abs(x)<=1e-12).sum()))


def paired_bootstrap(values, seed=20261025, reps=20000):
    x = np.asarray(values, dtype=float)
    out = describe(x)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (reps,len(x)))].mean(axis=1)
    out['ci95_bootstrap'] = [float(v) for v in np.quantile(means,[.025,.975])]
    return out
