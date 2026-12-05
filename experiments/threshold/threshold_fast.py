"""Reuse identical sorting/budget calculations; preserve original tie treatment."""
import numpy as np

def make_measure(api, budgets):
    score_cache = {}
    match_cache = {}
    def measure(unused_api, scores, rec, dec, support, corrupt, context):
        assert rec.any() and dec.any() and not np.any(rec & corrupt)
        key = tuple(context[k] for k in ['task','seed','arm','calibration'])
        if score_cache.get('key') != key:
            score_cache.clear()
            order = np.argsort(scores,kind='mergesort')[::-1]
            ordered = scores[order]
            starts = np.r_[0,np.flatnonzero(ordered[1:] != ordered[:-1])+1]
            score_cache.update(key=key,order=order,starts=starts,
                phi={b:api['randomized_top_budget'](scores,b) for b in budgets},
                auc=float(api['_binary_auc'](scores,corrupt)),pos={},neg={})
        order,starts = score_cache['order'],score_cache['starts']
        pk = context['dq']
        nk = (context['design'],context['rq'])
        if pk not in score_cache['pos']:
            pc=np.add.reduceat(dec[order].astype(np.int64),starts).astype(np.float64)
            score_cache['pos'][pk]=(pc,np.cumsum(pc))
        if nk not in score_cache['neg']:
            nc=np.add.reduceat(rec[order].astype(np.int64),starts).astype(np.float64)
            score_cache['neg'][nk]=(nc,np.cumsum(nc))
        pc,cp = score_cache['pos'][pk]
        nc,cn = score_cache['neg'][nk]
        match_arm=tuple(context[k] for k in ['task','seed','arm'])
        if match_cache.get('arm')!=match_arm:
            match_cache.clear();match_cache.update(arm=match_arm,pairs={})
        mk=(context['design'],context['rq'],context['dq'])
        if mk not in match_cache['pairs']:
            match_cache['pairs'][mk]=api['_caliper_matched_pairs'](support,rec,dec,.0025)
        ri,di=match_cache['pairs'][mk]
        row=dict(context,rec_n=int(rec.sum()),dec_n=int(dec.sum()),corrupt_n=int(corrupt.sum()),
                 pooled_auc=score_cache['auc'],matched_pairs=len(ri),mcc_auc=None,pair_concordance=None)
        if len(ri):
            row['mcc_auc']=api['_binary_auc'](scores[np.r_[ri,di]],np.r_[np.zeros(len(ri),bool),np.ones(len(di),bool)])
            row['pair_concordance']=api['_paired_concordance'](scores,ri,di)
        for budget,phi in score_cache['phi'].items():
            row[f'fir_b{budget:.2f}']=float(phi[rec].mean())
            row[f'recall_b{budget:.2f}']=float(phi[dec].mean())
        for target_fir in [.05,.10,.20,.25]:
            target=float(np.clip(target_fir,0.,1.)*rec.sum())
            full=int(np.searchsorted(cn,target,side='right'))
            selected_pos=float(cp[full-1]) if full else 0.
            selected_neg=float(cn[full-1]) if full else 0.
            if full<len(starts):
                fraction=(target-selected_neg)/max(nc[full],1.)
                selected_pos+=fraction*pc[full]
                selected_neg+=fraction*nc[full]
            assert abs(selected_neg/rec.sum()-target_fir)<1e-12
            row[f'recall_fir{target_fir:.2f}']=selected_pos/dec.sum()
        return row
    return measure
