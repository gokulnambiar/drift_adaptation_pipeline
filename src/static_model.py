from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression


@dataclass
class StaticBaseline:
    vectorizer: DictVectorizer
    classifier: LogisticRegression

    def predict_one(self, features: dict[str, float]) -> int:
        matrix = self.vectorizer.transform([features])
        return int(self.classifier.predict(matrix)[0])


def train_static_logistic_regression(
    feature_rows: list[dict[str, float]],
    targets: list[int],
) -> StaticBaseline:
    vectorizer = DictVectorizer(sparse=True)
    train_matrix = vectorizer.fit_transform(feature_rows)
    classifier = LogisticRegression(
        max_iter=500,
        solver="liblinear",
        random_state=42,
    )
    classifier.fit(train_matrix, targets)
    return StaticBaseline(vectorizer=vectorizer, classifier=classifier)
