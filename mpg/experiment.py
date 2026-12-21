from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from mpg.classifiers import build_classifier
from mpg.metrics import calculate_metrics
from mpg.resampling import apply_strategy


def run_configuration(df, features, config, scenario):
    X = df[features].copy()
    y = df["target"].astype(int).copy()
    n_splits = int(config["validation"]["n_splits"])
    if int(y.value_counts().min()) < n_splits:
        raise ValueError("A classe minoritária tem menos registros que n_splits.")

    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True,
        random_state=int(config["random_state"]),
    )
    folds, summaries = [], []
    for strategy in config["strategies"][scenario]:
        for clf_name in config["classifiers"]:
            logging.info("Cenário=%s | Estratégia=%s | Classificador=%s",
                         scenario, strategy, clf_name)
            clf_folds = []
            for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
                X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
                X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
                seed = int(config["random_state"]) + fold

                X_res, y_res, res_info = apply_strategy(
                    X_train, y_train, strategy, scenario, seed, config["mpg"]
                )
                model = build_classifier(
                    clf_name, scenario, seed, n_features=len(features)
                )
                model.fit(X_res, y_res)
                predictions = model.predict(X_test)
                metrics = calculate_metrics(y_test, predictions)
                row = {
                    "configuracao": config["id_configuracao"],
                    "cenario": scenario,
                    "estrategia": strategy,
                    "classificador": clf_name,
                    "fold": fold,
                    **metrics,
                    **res_info,
                }
                folds.append(row)
                clf_folds.append(row)
            metric_names = [
                "Recall", "Precision", "F1", "Specificity",
                "Accuracy", "Balanced_Accuracy", "MCC",
            ]
            summary = {
                "configuracao": config["id_configuracao"],
                "cenario": scenario,
                "estrategia": strategy,
                "classificador": clf_name,
                "folds_executados": len(clf_folds),
            }
            for metric in metric_names:
                values = [r[metric] for r in clf_folds]
                summary[f"{metric}_media"] = float(np.mean(values))
                summary[f"{metric}_dp"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            summaries.append(summary)
    return folds, summaries
