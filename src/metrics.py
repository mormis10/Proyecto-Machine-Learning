import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score

LABELS = ["A", "D", "H"]

def _onehot(y):
    return pd.get_dummies(pd.Categorical(y, categories=LABELS)).to_numpy(float)

def brier(y, P):
    return np.mean(np.sum((P - _onehot(y)) ** 2, axis=1))

def rps(y, P):
    """Ranked Probability Score: respeta que A < D < H."""
    return np.mean(np.sum((P.cumsum(1) - _onehot(y).cumsum(1)) ** 2, axis=1) / (len(LABELS) - 1))

def ece(y, P, bins=10):
    """ECE de la clase predicha (confianza vs. acierto real por bin)."""
    pred = np.array(LABELS)[P.argmax(1)]
    conf, ok = P.max(1), (pred == np.asarray(y)).astype(float)
    edges = np.linspace(conf.min(), conf.max() + 1e-9, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            total += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return total

def metricas(y, P):
    pred = np.array(LABELS)[P.argmax(1)]
    return dict(log_loss=log_loss(y, P, labels=LABELS), rps=rps(y, P),
                brier=brier(y, P), ece=ece(y, P), accuracy=accuracy_score(y, pred))