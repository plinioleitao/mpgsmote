from __future__ import annotations

import logging
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, HistGradientBoostingClassifier
)
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier


ALL_CLASSIFIERS = [
    "LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "GB", "ADA",
    "HGB", "XGB", "LGBM", "CAT", "NB", "QDA", "LDA", "MLP"
]


def _optional_models(random_state):
    models = {}
    try:
        from xgboost import XGBClassifier
        models["XGB"] = XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
            random_state=random_state, n_jobs=-1,
        )
    except ImportError:
        logging.warning("XGBoost não instalado; XGB será ignorado.")
    try:
        from lightgbm import LGBMClassifier
        models["LGBM"] = LGBMClassifier(
            n_estimators=250, learning_rate=0.05, random_state=random_state,
            verbosity=-1, class_weight="balanced",
        )
    except ImportError:
        logging.warning("LightGBM não instalado; LGBM será ignorado.")
    try:
        from catboost import CatBoostClassifier
        models["CAT"] = CatBoostClassifier(
            iterations=250, depth=6, learning_rate=0.05,
            verbose=False, random_seed=random_state,
        )
    except ImportError:
        logging.warning("CatBoost não instalado; CAT será ignorado.")
    return models


def build_classifier(name, scenario, random_state, n_features):
    name = name.upper()
    models = {
        "LR": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SGD": SGDClassifier(loss="hinge", max_iter=2000, tol=1e-3,
                             class_weight="balanced", random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="linear", class_weight="balanced", random_state=random_state),
        "DT": DecisionTreeClassifier(random_state=random_state, class_weight="balanced"),
        "RF": RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                     random_state=random_state, class_weight="balanced"),
        "ET": ExtraTreesClassifier(n_estimators=300, n_jobs=-1,
                                   random_state=random_state, class_weight="balanced"),
        "GB": GradientBoostingClassifier(random_state=random_state),
        "ADA": AdaBoostClassifier(random_state=random_state),
        "HGB": HistGradientBoostingClassifier(random_state=random_state),
        "NB": GaussianNB() if scenario == "ordinal" else CategoricalNB(),
        "QDA": QuadraticDiscriminantAnalysis(reg_param=0.1),
        "LDA": LinearDiscriminantAnalysis(),
        "MLP": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500,
                             early_stopping=True, random_state=random_state),
    }
    models.update(_optional_models(random_state))
    if name not in models:
        raise ValueError(f"Classificador não reconhecido: {name}")

    model = models[name]
    if scenario == "nominal" and name == "KNN":
        # Distância de Hamming nos códigos categóricos originais.
        model.set_params(metric="hamming", n_neighbors=5)
        return model

    # Para classificadores restantes, One-Hot dentro do pipeline evita
    # aprender categorias a partir do fold externo de teste.
    if scenario == "nominal":
        pre = ColumnTransformer(
            [("categorical", OneHotEncoder(handle_unknown="ignore"), list(range(n_features)))],
            remainder="drop",
            sparse_threshold=0.0,
        )
    else:
        pre = "passthrough"

    needs_scaling = name in {"LR", "SGD", "KNN", "SVM", "MLP", "LDA", "QDA"}
    steps = [("encoding", pre)]
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)
