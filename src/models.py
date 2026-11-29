from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import MODEL_COLS

COLSETS = {"elo": ["elo_diff"], "full": MODEL_COLS}

def get_xy(feats, idx, cols=MODEL_COLS):
    sub = feats.loc[idx]
    return sub[cols], sub["FTR"]


def make_logreg(C=1.0):
    """Regresión logística: ESCALA, porque es sensible a la escala de las variables.
    El scaler vive dentro del Pipeline, así que .fit(X_train) lo ajusta solo con train."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ])


def make_gboost(**params):
    """Gradient Boosting: los árboles no necesitan escalado, por eso no lleva StandardScaler."""
    base = dict(max_iter=300, learning_rate=0.03, max_depth=2, min_samples_leaf=50,
                l2_regularization=1.0, max_features=0.5,
                early_stopping=False, random_state=0)
    base.update(params)
    return Pipeline([("clf", HistGradientBoostingClassifier(**base))])