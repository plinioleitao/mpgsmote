from mpg.metrics import calculate_metrics


def test_metricas_basicas():
    result = calculate_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert result["Recall"] == 1.0
    assert result["Specificity"] == 0.5
    assert "MCC" in result
