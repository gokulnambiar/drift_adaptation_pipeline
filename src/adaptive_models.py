from __future__ import annotations

from river import linear_model
from river import optim
from river import preprocessing
from river import tree


def build_adaptive_models() -> dict[str, object]:
    return {
        "online_logreg": preprocessing.StandardScaler()
        | linear_model.LogisticRegression(
            optimizer=optim.SGD(0.05),
            l2=1e-4,
        ),
        "hoeffding_tree": tree.HoeffdingTreeClassifier(
            grace_period=200,
            leaf_prediction="nba",
        ),
    }
