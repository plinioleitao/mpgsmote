from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from kmodes.kmodes import KModes
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE, SMOTEN


def _profiles(majority: pd.DataFrame, labels: np.ndarray, features: list[str]) -> dict:
    profiles = {}
    for cluster in np.unique(labels):
        part = majority.loc[labels == cluster, features]
        profiles[int(cluster)] = {
            col: (part[col].value_counts(normalize=True)).to_dict()
            for col in features
        }
    return profiles


def _profile_score(row: np.ndarray, profile: dict, features: list[str]) -> float:
    return float(np.mean([
        profile[col].get(value, 0.0) for col, value in zip(features, row)
    ]))


def mpg_resample(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    scenario: str,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Gera sintéticos na classe minoritária, ajustando tudo só no fold de treino."""
    features = list(X.columns)
    counts = y.value_counts()
    if len(counts) != 2:
        raise ValueError("MPG exige exatamente duas classes.")
    majority_label = int(counts.idxmax())
    minority_label = int(counts.idxmin())
    majority = X.loc[y == majority_label].reset_index(drop=True)
    minority = X.loc[y == minority_label].reset_index(drop=True)
    if len(minority) < 2 or len(majority) < 2:
        raise ValueError("Cada classe precisa ter pelo menos duas observações.")

    k = min(int(params["K"]), len(majority))
    if scenario == "ordinal":
        clusterer = KMeans(
            n_clusters=k,
            n_init=int(params["kmeans_n_init"]),
            max_iter=int(params["kmeans_max_iter"]),
            random_state=random_state,
        )
        labels = clusterer.fit_predict(majority[features].astype(float))
        centers = clusterer.cluster_centers_
        def nearest_cluster(row):
            distances = np.linalg.norm(centers - row.astype(float), axis=1)
            return int(np.argmin(distances))
        neighbor_metric = "euclidean"
    else:
        # K-Modes trabalha com categorias e dissimilaridade de matching.
        clusterer = KModes(
            n_clusters=k,
            init="Huang",
            n_init=int(params["kmeans_n_init"]),
            max_iter=int(params["kmeans_max_iter"]),
            random_state=random_state,
            verbose=0,
        )
        labels = clusterer.fit_predict(majority[features].astype(str))
        modes = np.asarray(clusterer.cluster_centroids_, dtype=object)
        def nearest_cluster(row):
            distances = np.mean(modes != row.astype(str), axis=1)
            return int(np.argmin(distances))
        neighbor_metric = "hamming"

    profiles = _profiles(majority, labels, features)
    taus = {}
    for cluster_id in range(k):
        idx = np.where(labels == cluster_id)[0]
        scores = [
            _profile_score(majority.iloc[i][features].to_numpy(), profiles[cluster_id], features)
            for i in idx
        ]
        taus[cluster_id] = max(
            float(np.percentile(scores, params["percentil_p"])) if scores else 0.0,
            float(params["tau_min"]),
        )

    rows = []
    colors = []
    for _, row in minority.iterrows():
        values = row[features].to_numpy()
        cluster = nearest_cluster(values)
        score = _profile_score(values, profiles[cluster], features)
        if score < params["gamma_V"]:
            color = "Verde"
        elif score < params["gamma_A"]:
            color = "Amarelo"
        else:
            color = "Vermelho"
        rows.append((cluster, score))
        colors.append(color)

    minor = minority.copy()
    minor["_cluster"] = [r[0] for r in rows]
    minor["_score"] = [r[1] for r in rows]
    minor["_color"] = colors
    green = minor[minor["_color"] == "Verde"]
    yellow = minor[minor["_color"] == "Amarelo"]
    red = minor[minor["_color"] == "Vermelho"]
    yellow_sample = yellow.sample(
        frac=float(params["alpha"]), random_state=random_state
    ) if len(yellow) else yellow
    pool = pd.concat([green, yellow_sample], ignore_index=True)
    if len(pool) < 2:
        raise ValueError(
            "Pool MPG com menos de duas sementes. Ajuste gamma_V/gamma_A/alpha."
        )

    weights = np.where(
        pool["_color"].eq("Verde"),
        float(params["peso_verde"]),
        float(params["peso_amarelo"]),
    )
    if weights.sum() <= 0:
        raise ValueError("Os pesos do pool não permitem selecionar sementes.")
    probabilities = weights / weights.sum()

    target_n = max(0, int(np.floor(
        float(params["rho"]) * (len(majority) - len(minority))
    )))
    rng = np.random.default_rng(random_state)
    pool_values = pool[features].to_numpy()
    nn = NearestNeighbors(
        n_neighbors=min(int(params["k_neighbors"]) + 1, len(pool)),
        metric=neighbor_metric,
    )
    nn.fit(pool_values.astype(float))

    original = set(map(tuple, X.to_numpy())) if params["Sobreposicao"] == 0 else set()
    accepted = []
    attempts = 0
    limit = int(params["beta"] * max(target_n, 1))
    if params["Sobreposicao"] == 0:
        limit *= 2

    while len(accepted) < target_n and attempts < limit:
        attempts += 1
        seed_idx = int(rng.choice(len(pool), p=probabilities))
        seed = pool_values[seed_idx]
        _, indices = nn.kneighbors(
            seed.reshape(1, -1).astype(float)
        )
        neighbors = [i for i in indices[0] if i != seed_idx]
        if not neighbors:
            continue
        other = pool_values[int(rng.choice(neighbors))]
        if scenario == "ordinal":
            lam = rng.uniform()
            candidate = np.rint(seed.astype(float) + lam * (other.astype(float) - seed.astype(float)))
        else:
            choose_seed = rng.integers(0, 2, size=len(features)).astype(bool)
            candidate = np.where(choose_seed, seed, other)

        candidate_key = tuple(candidate.tolist())
        if params["Sobreposicao"] == 0 and candidate_key in original:
            continue

        if scenario == "ordinal":
            cluster = nearest_cluster(candidate.astype(float))
        else:
            cluster = nearest_cluster(candidate.astype(str))
        score = _profile_score(candidate, profiles[cluster], features)
        if score < taus[cluster]:
            accepted.append(candidate)

    if len(accepted) < target_n:
        logging.warning(
            "MPG gerou %d de %d sintéticos após %d tentativas.",
            len(accepted), target_n, attempts
        )

    synthetic = pd.DataFrame(accepted, columns=features)
    X_out = pd.concat([X.reset_index(drop=True), synthetic], ignore_index=True)
    y_out = pd.concat([
        y.reset_index(drop=True),
        pd.Series([minority_label] * len(synthetic), name=y.name),
    ], ignore_index=True)
    info = {
        "synthetic_count": len(synthetic),
        "synthetic_target": target_n,
        "green": len(green),
        "yellow": len(yellow),
        "red": len(red),
        "pool": len(pool),
        "attempts": attempts,
    }
    return X_out, y_out, info


def apply_strategy(X, y, strategy, scenario, random_state, params):
    if strategy == "original":
        return X.copy(), y.copy(), {"synthetic_count": 0}
    if strategy == "smote":
        sampler = SMOTE(
            random_state=random_state,
            k_neighbors=min(5, int(y.value_counts().min()) - 1),
        )
    elif strategy == "smoten":
        sampler = SMOTEN(
            random_state=random_state,
            k_neighbors=min(5, int(y.value_counts().min()) - 1),
        )
    elif strategy in {"mpg_smote", "mpg_smoten"}:
        return mpg_resample(X, y, params, scenario, random_state)
    else:
        raise ValueError(f"Estratégia desconhecida: {strategy}")
    Xr, yr = sampler.fit_resample(X, y)
    return pd.DataFrame(Xr, columns=X.columns), pd.Series(yr, name=y.name), {
        "synthetic_count": len(yr) - len(y)
    }
