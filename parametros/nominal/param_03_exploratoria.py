CONFIG = {
    "id_configuracao": "param_03_exploratoria_nominal",

    "scenarios": ["nominal"],

    "strategies": {
        "nominal": ["original", "smoten", "mpg_smoten"],
    },

    "classifiers": [
        "LR", "SGD", "KNN", "SVM", "DT", "RF", "ET", "GB", "ADA",
        "HGB", "XGB", "LGBM", "CAT", "NB", "QDA", "LDA", "MLP",
    ],

    "mpg": {
        "Sobreposicao": 1,

        "K": 12,
        "kmeans_n_init": 10,
        "kmeans_max_iter": 300,

        "gamma_V": 0.45,
        "gamma_A": 0.65,

        "alpha": 0.70,
        "peso_verde": 2.0,
        "peso_amarelo": 1.0,

        "k_neighbors": 5,

        "rho": 0.90,
        "beta": 40,

        "percentil_p": 70,
        "tau_min": 0.45,
    },

    "validation": {
        "n_splits": 10,
        "shuffle": True,
    },

    "random_state": 42,
}
