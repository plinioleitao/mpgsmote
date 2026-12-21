from __future__ import annotations

from pathlib import Path

import pandas as pd
import re
import unicodedata

URL_SEER = (
    "https://raw.githubusercontent.com/plinioleitao/mpg-smote/"
    "refs/heads/main/dataset/seer.csv"
)
COL_LIVER = "SEER Combined Mets at DX-liver (2010+)"
COL_LUNG = "SEER Combined Mets at DX-lung (2010+)"


def _safe_feature_names(columns: list[str]) -> tuple[list[str], dict[str, str]]:
    """Normaliza nomes para um conjunto conservador compatível com boosters.

    Mantém um mapeamento nome_original -> nome_seguro. Os valores das colunas
    não são modificados. São usados somente caracteres ASCII alfanuméricos e
    sublinhado, evitando restrições do XGBoost e do LightGBM.
    """
    mapping: dict[str, str] = {}
    used: set[str] = set()
    safe_names: list[str] = []

    for original in columns:
        original_text = str(original)
        normalized = unicodedata.normalize("NFKD", original_text)
        normalized = normalized.encode("ascii", "ignore").decode("ascii")
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", normalized)
        safe = re.sub(r"_+", "_", safe).strip("_")
        if not safe:
            safe = "feature"
        if safe[0].isdigit():
            safe = f"feature_{safe}"

        base = safe
        suffix = 2
        while safe in used:
            safe = f"{base}_{suffix}"
            suffix += 1

        used.add(safe)
        safe_names.append(safe)
        mapping[original_text] = safe

    return safe_names, mapping


def load_seer(local_path: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Lê o CSV, constrói target=1 se fígado OU pulmão for Yes."""
    df = pd.read_csv(local_path if local_path else URL_SEER)
    required = [COL_LIVER, COL_LUNG]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas de metástase ausentes: {missing}")

    positive = df[COL_LIVER].eq("Yes") | df[COL_LUNG].eq("Yes")
    unknown_without_positive = df[required].isna().any(axis=1) & ~positive
    df = df.loc[~unknown_without_positive].copy()
    df["target"] = positive.loc[df.index].astype(int)
    df = df.drop(columns=required).reset_index(drop=True)

    original_features = [c for c in df.columns if c != "target"]
    safe_features, feature_name_mapping = _safe_feature_names(original_features)
    df = df.rename(columns=feature_name_mapping)
    features = safe_features
    # Mantém o mapeamento para auditoria e interpretação posterior.
    df.attrs["feature_name_mapping"] = feature_name_mapping
    for col in features:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if df[features].isna().any().any():
        raise ValueError(
            "Há valores ausentes nas features. Defina previamente uma política "
            "de imputação; o programa não os remove silenciosamente."
        )
    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError("O alvo precisa ser binário.")
    return df, features
