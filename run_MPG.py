from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from mpg.config import load_config, validate_config
from mpg.data import load_seer
from mpg.experiment import run_configuration


def read_config_list(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Lista de configurações não encontrada: {path}")
    items = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        name = raw.strip()
        if not name or name.startswith("#"):
            continue
        p = Path(name)
        if not p.is_absolute():
            p = path.resolve().parent / p
        if not p.exists():
            raise FileNotFoundError(f"Configuração indicada na lista não existe: {p}")
        items.append(p.resolve())
    if not items:
        raise ValueError("A lista não contém arquivos de configuração.")
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Executa experimentos MPG/SMOTE/SMOTEN nos cenários ordinal e nominal."
    )
    parser.add_argument("lista", help="Arquivo .txt com uma configuração .py por linha.")
    parser.add_argument("--dados", default="dados/seer.csv",
                        help="CSV local. Se não existir, usa a URL definida em mpg/data.py.")
    parser.add_argument("--saida", default="resultados",
                        help="Diretório raiz para os resultados.")
    parser.add_argument("--somente", choices=["ordinal", "nominal", "ambos"], default="ambos")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    config_paths = read_config_list(Path(args.lista))
    data_path = Path(args.dados)
    if not data_path.is_absolute():
        data_path = project_dir / data_path

    df, feature_columns = load_seer(data_path if data_path.exists() else None)
    print(f"Base carregada: {len(df):,} linhas; {len(feature_columns)} atributos.")
    print(f"Distribuição do alvo: {df['target'].value_counts().sort_index().to_dict()}")

    output_root = Path(args.saida)
    if not output_root.is_absolute():
        output_root = project_dir / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    for config_path in config_paths:
        config = load_config(config_path)
        validate_config(config)
        scenarios = config["scenarios"]
        if args.somente != "ambos":
            scenarios = [s for s in scenarios if s == args.somente]
        if not scenarios:
            print(f"Nenhum cenário selecionado para {config_path.name}; ignorado.")
            continue

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_id = f"{config['id_configuracao']}_{stamp}"
        run_dir = output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(config_path, run_dir / config_path.name)
        (run_dir / "configuracao.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        log_path = run_dir / "execucao.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[logging.FileHandler(log_path, encoding="utf-8"),
                      logging.StreamHandler(sys.stdout)],
            force=True,
        )
        logging.info("Iniciando %s", run_id)
        logging.info("Arquivo de configuração: %s", config_path)

        all_folds, all_summaries = [], []
        for scenario in scenarios:
            folds, summaries = run_configuration(
                df=df,
                features=feature_columns,
                config=config,
                scenario=scenario,
            )
            all_folds.extend(folds)
            all_summaries.extend(summaries)

        pd.DataFrame(all_folds).to_csv(
            run_dir / "resultados_por_fold.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(all_summaries).to_csv(
            run_dir / "resultados_resumidos.csv", index=False, encoding="utf-8-sig"
        )
        manifest = {
            "run_id": run_id,
            "configuracao": config_path.name,
            "inicio_fim_aproximado": datetime.now().isoformat(timespec="seconds"),
            "cenarios_executados": scenarios,
            "n_registros": int(len(df)),
            "features": feature_columns,
            "mapeamento_nomes_features": df.attrs.get("feature_name_mapping", {}),
            "target_distribution": {
                str(k): int(v) for k, v in df["target"].value_counts().items()
            },
            "python": sys.version,
        }
        (run_dir / "manifesto.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logging.info("Concluído. Resultados em %s", run_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
