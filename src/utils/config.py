import yaml
from typing import Any, Dict
from src.utils.paths import get_absolute_path


def load_config(config_path_relative: str = "configs/experiment.yaml") -> Dict[str, Any]:
    """Loads the YAML configuration file and converts relative path strings to absolute paths.

    Args:
        config_path_relative: Path to the YAML file relative to the project root.

    Returns:
        A dictionary containing the parsed configuration with absolute paths where applicable.
    """
    abs_config_path = get_absolute_path(config_path_relative)
    if not abs_config_path.exists():
        raise FileNotFoundError(f"Configuration file not found at {abs_config_path}")

    with open(abs_config_path, "r") as f:
        config = yaml.safe_load(f)

    # Convert paths in the 'data' section
    if "data" in config:
        for key in ["raw_path", "train_path", "val_path", "test_path", "preprocessor_path"]:
            if key in config["data"]:
                config["data"][key] = str(get_absolute_path(config["data"][key]))
        if "processed_dir" in config["data"]:
            config["data"]["processed_dir"] = str(get_absolute_path(config["data"]["processed_dir"]))

    # Convert paths in 'baselines'
    if "baselines" in config and "results_path" in config["baselines"]:
        config["baselines"]["results_path"] = str(get_absolute_path(config["baselines"]["results_path"]))

    # Convert paths in 'mlp'
    if "mlp" in config:
        for key in ["checkpoint_path", "curves_plot_path", "history_csv_path"]:
            if key in config["mlp"]:
                config["mlp"][key] = str(get_absolute_path(config["mlp"][key]))

    # Convert paths in 'evaluation'
    if "evaluation" in config:
        for key in ["confusion_matrix_path", "roc_curve_path", "pr_curve_path", "threshold_plot_path", "comparison_report_path", "shap_beeswarm_path", "shap_bar_path"]:
            if key in config["evaluation"]:
                config["evaluation"][key] = str(get_absolute_path(config["evaluation"][key]))

    return config
