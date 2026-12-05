"""Summarize policy returns and paired repair effects across seeds."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from common import write_json,native
from run_queue import valid_result


def csv_write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([native(r) for r in rows])


def describe(x):
    x=np.asarray(x,float)
    if not len(x):return dict(n=0,mean=None,sd=None,ci95_low=None,ci95_high=None)
    sd=float(x.std(ddof=1)) if len(x)>1 else None
    half=float(t.ppf(.975,len(x)-1)*sd/np.sqrt(len(x))) if sd is not None else None
    return dict(n=len(x),mean=float(x.mean()),sd=sd,ci95_low=float(x.mean()-half) if half is not None else None,
                ci95_high=float(x.mean()+half) if half is not None else None)


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);a=p.parse_args()
    jobs=json.loads((a.prepared/'jobs.json').read_text());protocol=json.loads((a.prepared/'protocol.json').read_text())
    rows=[];missing=[]
    for j in jobs:
        if not valid_result(a.prepared,j,protocol):missing.append(j['run_id']);continue
        result=json.loads((a.prepared/'runs'/j['run_id']/'result.json').read_text())
        row=dict(j,primary_score=result['primary_score'],updates=result['updates'])
        audit=result['audits'][-1]
        if j['algorithm']=='riql':
            row.update(REC_attenuation=audit['huber_relative_attenuation']['REC_mean_intervention'],
                       DEC_attenuation=audit['huber_relative_attenuation']['DEC_mean_intervention'],
                       actor_weight_REC=audit['actor_weight_REC'],actor_weight_DEC=audit['actor_weight_DEC'])
        else:
            row.update(REC_attenuation=audit['actual_current_target_attenuation']['REC_mean_intervention'],
                DEC_attenuation=audit['actual_current_target_attenuation']['DEC_mean_intervention'],
                DEC_initial_action_MSE=audit['DEC_initial_action_MSE'],DEC_remaining_action_MSE=audit['DEC_remaining_action_MSE'],
                REC_remaining_action_MSE=audit['REC_remaining_action_MSE'],REC_modified_fraction=audit['REC_modified_fraction'],
                corrupt_improved_fraction=audit['corrupt_improved_fraction'],corrupt_worsened_fraction=audit['corrupt_worsened_fraction'],
                corrupt_error_halved_fraction=audit['corrupt_error_halved_fraction'],correction_events=result['correction_events'])
        rows.append(row)
    csv_write(a.prepared/'all_runs.csv',rows)
    groups=[]
    for task in ['hopper','walker2d']:
        for arm in ['clean','random_global','dense_support']:
            for algorithm in ['rdt_repair_off','rdt_repair_on','riql']:
                current=[r for r in rows if (r['task'],r['arm'],r['algorithm'])==(task,arm,algorithm)]
                expected=sum((j['task'],j['arm'],j['algorithm'])==(task,arm,algorithm) for j in jobs)
                if expected:groups.append(dict(task=task,arm=arm,algorithm=algorithm,expected_n=expected,
                    **describe([r['primary_score'] for r in current])))
    csv_write(a.prepared/'policy_summary.csv',groups)
    lookup={(r['task'],r['arm'],r['algorithm'],r['seed']):r for r in rows}
    pair_rows=[]
    for task in ['hopper','walker2d']:
        for arm in ['random_global','dense_support']:
            for seed in protocol['seeds']:
                on=lookup.get((task,arm,'rdt_repair_on',seed));off=lookup.get((task,arm,'rdt_repair_off',seed))
                if on and off:
                    pair_rows.append(dict(task=task,arm=arm,seed=seed,
                        score_repair_on_minus_off=on['primary_score']-off['primary_score'],
                        DEC_remaining_MSE_on_minus_off=on['DEC_remaining_action_MSE']-off['DEC_remaining_action_MSE'],
                        REC_remaining_MSE_on_minus_off=on['REC_remaining_action_MSE']-off['REC_remaining_action_MSE']))
    csv_write(a.prepared/'paired_repair_effects.csv',pair_rows)
    paired_summary=[]
    for task in ['hopper','walker2d']:
        for arm in ['random_global','dense_support']:
            current=[r for r in pair_rows if (r['task'],r['arm'])==(task,arm)]
            for metric in ['score_repair_on_minus_off','DEC_remaining_MSE_on_minus_off','REC_remaining_MSE_on_minus_off']:
                paired_summary.append(dict(task=task,arm=arm,metric=metric,expected_n=3,**describe([r[metric] for r in current])))
    csv_write(a.prepared/'paired_repair_summary.csv',paired_summary)
    status=dict(expected_runs=len(jobs),completed_valid_runs=len(rows),missing_or_invalid=missing,all_complete=not missing)
    write_json(a.prepared/'SUMMARY.json',status)
    text=['# RDT and RIQL results','',f'有效完成 {len(rows)}/{len(jobs)}。主要回报为最后五个检查点、每点十个评估回合的均值。','',
        '|任务|放置|算法|完成/预定|标准化回报（mean ± SD）|','|---|---|---|---:|---:|']
    for r in groups:
        value='待完成' if r['mean'] is None else f"{r['mean']:.2f}"+(f" ± {r['sd']:.2f}" if r['sd'] is not None else '')
        text.append(f"|{r['task']}|{r['arm']}|{r['algorithm']}|{r['n']}/{r['expected_n']}|{value}|")
    text+=['','clean 使用各任务各算法的首个种子；repair on/off 使用相同数据、噪声和训练种子。RDT 运行 100k 次更新，RIQL 运行 1M 次更新。',
           'RDT 实验使用动作污染。DEC 组沿用原始标签；抑制量基于当前修复目标，剩余误差对照干净动作计算。',
           '逐种子回报、抑制、实际剩余污染和 clean REC 误改见 all_runs.csv；配对差值及小样本 t 区间见 paired_repair_summary.csv。']
    (a.prepared/'results.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(status,indent=2))


if __name__=='__main__':main()
