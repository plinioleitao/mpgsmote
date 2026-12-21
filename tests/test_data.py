from mpg.data import _safe_feature_names


def test_safe_feature_names_for_boosters():
    original = [
        "Age recode with <1 year olds",
        'Race: "White", [Black] {Other}',
        "Histologic Type ICD-O-3",
    ]
    safe, mapping = _safe_feature_names(original)

    assert len(safe) == len(original)
    assert len(set(safe)) == len(safe)
    assert all(name and name.replace("_", "").isalnum() and name.isascii() for name in safe)
    assert mapping[original[0]] == safe[0]
