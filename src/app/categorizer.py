# src/app/categorizer.py
from dataclasses import dataclass
from typing import List
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from .text_utils import join_text

@dataclass
class PredictResult:
    y_pred: List[str]
    y_prob: List[float]

class NatureClassifier:
    def __init__(self, random_state: int = 42) -> None:
        self.pipeline: Pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=3,
                max_features=100_000,
                stop_words=None,       # keep None (no built-in FR list)
                sublinear_tf=True
            )),
            ("clf", LogisticRegression(
                max_iter=300,
                class_weight="balanced",
                multi_class="multinomial",
                solver="saga",
                random_state=random_state
            ))
        ])
        self.fitted = False
        self.classes_: List[str] = []
        self.random_state = random_state

    def _build_text_corpus(self, df: pd.DataFrame) -> List[str]:
        parts = []
        for _, row in df.iterrows():
            parts.append(join_text([row.get("title"), row.get("description"), row.get("universe")]))
        return parts

    def fit(self, df: pd.DataFrame) -> None:
        if "nature" not in df.columns:
            raise ValueError("La colonne 'nature' est requise pour l'entraînement.")
        X = self._build_text_corpus(df)
        y = df["nature"].astype(str).tolist()
        self.pipeline.fit(X, y)
        self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        self.fitted = True

    def predict_with_proba(self, df: pd.DataFrame) -> PredictResult:
        if not self.fitted:
            raise RuntimeError("Modèle non entraîné. Appelle .fit() d'abord.")
        X = self._build_text_corpus(df)
        probs = self.pipeline.predict_proba(X)
        idx = probs.argmax(axis=1)
        y_pred = [self.classes_[i] for i in idx]
        y_max = [float(probs[i, j]) for i, j in enumerate(idx)]
        return PredictResult(y_pred=y_pred, y_prob=y_max)

    # 👇👇 MOVE THIS INSIDE THE CLASS (indentation matters)
    def oof_predict_with_proba(self, df: pd.DataFrame, n_splits: int = 5) -> PredictResult:
        """
        Out-of-fold predictions to avoid data leakage.
        Falls back to simple fit/predict if stratified K-fold is impossible (rare classes).
        """
        if "nature" not in df.columns:
            raise ValueError("La colonne 'nature' est requise pour l'entraînement.")
        X_all = np.array(self._build_text_corpus(df))
        y_all = df["nature"].astype(str).to_numpy()

        # Handle rare classes
        vc = pd.Series(y_all).value_counts()
        min_count = int(vc.min())
        if len(vc) < 2 or min_count < 2:
            self.fit(df)
            return self.predict_with_proba(df)

        n_s = min(n_splits, min_count)
        if n_s < 2:
            self.fit(df)
            return self.predict_with_proba(df)

        oof_probs = np.zeros((len(df),), dtype=float)
        oof_pred_idx = np.zeros((len(df),), dtype=int)
        classes_: List[str] = []

        skf = StratifiedKFold(n_splits=n_s, shuffle=True, random_state=self.random_state)
        for train_idx, valid_idx in skf.split(X_all, y_all):
            X_tr, y_tr = X_all[train_idx].tolist(), y_all[train_idx].tolist()
            X_va = X_all[valid_idx].tolist()

            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=5,
                    max_features=50_000,
                    stop_words=None,
                    sublinear_tf=True
                )),
                ("clf", LogisticRegression(
                    max_iter=300,
                    class_weight="balanced",
                    multi_class="multinomial",
                    solver="saga",
                    random_state=self.random_state
                ))
            ])
            pipe.fit(X_tr, y_tr)

            if not classes_:
                classes_ = list(pipe.named_steps["clf"].classes_)
            probs = pipe.predict_proba(X_va)
            idx = probs.argmax(axis=1)
            oof_pred_idx[valid_idx] = idx
            oof_probs[valid_idx] = probs[np.arange(len(idx)), idx]

        y_pred = [classes_[i] for i in oof_pred_idx]
        self.classes_ = classes_
        return PredictResult(y_pred=y_pred, y_prob=oof_probs.tolist())

