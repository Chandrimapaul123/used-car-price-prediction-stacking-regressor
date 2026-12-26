from pathlib import Path
from src.train import run_pipeline


def test_used_car_stacking_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    models = {m["model"]: m for m in results["models"]}
    assert models["StackingRegressor"]["r2"] >= 0.92
    assert models["StackingRegressor"]["rmse"] < models["Ridge"]["rmse"]

    for fname in [
        "metrics.json",
        "model_comparison.csv",
        "meta_learner_weights.csv",
        "stacking_comparison_weights.png",
        "actual_vs_predicted_residuals.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
