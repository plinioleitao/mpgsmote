from pathlib import Path

from mpg.config import load_config, validate_config


def test_configuracoes_ordinal_e_nominal_validas():
    root = Path(__file__).parents[1]
    for scenario, expected in [("ordinal", {"original", "smote", "mpg_smote"}),
                               ("nominal", {"original", "smoten", "mpg_smoten"})]:
        for path in sorted((root / "parametros" / scenario).glob("*.py")):
            config = load_config(path)
            validate_config(config)
            assert config["scenarios"] == [scenario]
            assert set(config["strategies"][scenario]) == expected
            assert config["id_configuracao"].endswith(scenario)
