"""Compare runs: python3 compare.py r1 r3 ...  (selection = val F1@thr - 0.5*val C+ FPR)."""
import json, sys
for r in sys.argv[1:]:
    m = json.load(open(f'out/{r}/metrics.json'))
    get = lambda s: m['sets'][s]['new']['chosen']
    v = get('val'); sel = v['overall']['macro_f1'] - 0.5 * v['bins']['C+']['fpr']
    print(f"{r} select={sel:.3f} best_ep={m['best_epoch']} thr={m['threshold']} trainacc={m['history'][m['best_epoch']-1]['train_acc']:.3f}")
    for s in ['val', 'test', 'test_unseen_source', 'test_scvd_only']:
        o, b = get(s)['overall'], get(s)['bins']
        f = lambda k, x: f"{b[x][k]:.3f}" if x in b and b[x].get(k) is not None else '-'
        print(f"  {s:19s} f1 {o['macro_f1']:.3f} auc {o['auc']:.3f} acc {o['accuracy']:.3f} rec {o['recall']:.3f} fpr {o['fpr']:.3f}"
              f" | fpr C {f('fpr','C')} D {f('fpr','D')} C+ {f('fpr','C+')} | rec C+ {f('recall','C+')}")
