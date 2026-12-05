"""Serial GPU queue with per-job status and resumable training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from common import write_json


def valid_result(prepared,job,protocol):
    folder=prepared/'runs'/job['run_id']
    path=folder/'result.json'
    if not path.exists(): return False
    value=json.loads(path.read_text())
    family='riql' if job['algorithm']=='riql' else 'rdt'
    return (value.get('completed') is True and value.get('reportable') is True and value.get('job')==job
        and value.get('updates')==protocol[family]['updates']
        and value.get('primary_steps')==protocol[family]['primary_steps']
        and value.get('primary_score') is not None
        and value.get('config', {}).get('protocol')==protocol
        and value.get('config', {}).get('job')==job
        and set(protocol[family]['primary_steps']).issubset({x['step'] for x in value.get('evaluations',[])}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--official-root',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--algorithm',choices=['rdt','riql'],help='Optional separated queue; default all40')
    a=p.parse_args()
    protocol=json.loads((a.prepared/'protocol.json').read_text())
    jobs=json.loads((a.prepared/'jobs.json').read_text())
    if a.algorithm: jobs=[j for j in jobs if (j['algorithm']=='riql')==(a.algorithm=='riql')]
    states=[]
    for job in jobs:
        folder=a.prepared/'runs'/job['run_id'];folder.mkdir(parents=True,exist_ok=True)
        if valid_result(a.prepared,job,protocol):
            states.append(dict(run_id=job['run_id'],status='complete_cached'));continue
        if (folder/'result.json').exists():
            # Keep invalid results and record their failure status.
            states.append(dict(run_id=job['run_id'],status='invalid_existing_result'))
            write_json(folder/'FAILED.json',dict(error='Existing result fails budget/configuration/completeness validation'))
            continue
        cmd=[sys.executable,str(Path(__file__).with_name('run_job.py')),'--prepared',str(a.prepared),
             '--official-root',str(a.official_root),'--run-id',job['run_id'],'--threads',str(a.threads)]
        started=time.monotonic()
        print('START',job['run_id'],flush=True)
        with (folder/'run.log').open('a',encoding='utf-8') as log:
            outcome=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        good=outcome.returncode==0 and valid_result(a.prepared,job,protocol)
        row=dict(run_id=job['run_id'],status='complete' if good else 'failed',
            returncode=outcome.returncode,elapsed_seconds=time.monotonic()-started)
        states.append(row)
        if not good: write_json(folder/'FAILED.json',row)
        write_json(a.prepared/'QUEUE_STATUS.json',dict(total_jobs=len(jobs),finished_entries=len(states),states=states))
        print(row,flush=True)
    bad=[x for x in states if not x['status'].startswith('complete')]
    write_json(a.prepared/'QUEUE_STATUS.json',dict(total_jobs=len(jobs),finished_entries=len(states),states=states,
        all_successful=not bad))
    subprocess.run([sys.executable,str(Path(__file__).with_name('summarize.py')),'--prepared',str(a.prepared)],check=False)
    raise SystemExit(1 if bad else 0)


if __name__=='__main__':
    main()
