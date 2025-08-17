import numpy as np

def sweep_threshold(pos_sims, neg_sims, start=0.30, end=0.60, step=0.01):
    best_t, best_f1 = start, -1.0
    ts = np.arange(start, end+1e-9, step)
    for t in ts:
        tp = (pos_sims >= t).mean()
        fp = (neg_sims >= t).mean()
        prec = tp / (tp + fp + 1e-9)
        rec  = tp
        f1 = 2*prec*rec/(prec+rec+1e-9)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t, best_f1
