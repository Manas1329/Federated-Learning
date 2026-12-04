import json
import sys
from pathlib import Path

# Paths are resolved relative to THIS file (federated_healthcare/src/paths.py)
# src -> federated_healthcare -> Federated-Learning (Project Root)
SRC_DIR = Path(__file__).resolve().parent
FEDERATED_HEALTHCARE_DIR = SRC_DIR.parent
PROJECT_ROOT = FEDERATED_HEALTHCARE_DIR.parent

# Inject project root robustly so that `import federated_healthcare` works anywhere
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Script & Test Directories
SCRIPTS_DIR = SRC_DIR / "scripts"
TESTS_DIR = SRC_DIR / "tests"

# Core Directories
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = FEDERATED_HEALTHCARE_DIR / "models"
DASHBOARD_DIR = FEDERATED_HEALTHCARE_DIR / "dashboard"

# Results & Plots Output Structure (Centralized)
RESULTS_DIR = DASHBOARD_DIR / "results"
ADSM_RESULTS_DIR = RESULTS_DIR / "ADSM_results"
EXPERIMENTS_RESULTS_DIR = ADSM_RESULTS_DIR / "experiments"

PLOTS_DIR = DASHBOARD_DIR / "plots"
FIGURES_DIR = PLOTS_DIR / "figures"
REPORTS_DIR = DASHBOARD_DIR / "classification_reports"

# Periodic Retraining Directories
APPROVED_MODELS_DIR = MODELS_DIR / "approved"
RUNS_MODELS_DIR = MODELS_DIR / "runs"
RUNS_RESULTS_DIR = RESULTS_DIR

# Ensure core directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ADSM_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
APPROVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_run_results_dir(suffix: str) -> Path:
    """Resolve the latest run directory for a mode, retaining legacy fallback."""
    if suffix not in {"a_pure", "b_quantized", "c_dp"}:
        raise ValueError(f"Unknown results suffix: {suffix!r}")
    pointer_path = RESULTS_DIR / "active_runs" / f"{suffix}.json"
    if not pointer_path.is_file():
        return RESULTS_DIR / suffix
    with open(pointer_path, "r", encoding="utf-8") as pointer_file:
        pointer = json.load(pointer_file)
    if not isinstance(pointer, dict):
        raise ValueError(f"Invalid active run pointer: {pointer_path}")
    run_id = pointer.get("run_id")
    if (
        not isinstance(run_id, str)
        or run_id in ("", ".", "..")
        or Path(run_id).name != run_id
    ):
        raise ValueError(f"Invalid active run pointer: {pointer_path}")
    run_results_dir = RUNS_RESULTS_DIR / run_id
    if not run_results_dir.is_dir():
        nested_run_results_dir = RUNS_RESULTS_DIR / "runs" / run_id
        if not nested_run_results_dir.is_dir():
            raise FileNotFoundError(
                f"Active run {run_id!r} has no results directory: "
                f"{run_results_dir} or {nested_run_results_dir}"
            )
        run_results_dir = nested_run_results_dir
    return run_results_dir


def resolve_data_path(env_data_path: str | None = None, client_name: str | None = None) -> Path:
    """
    Resolve the requested client dataset without substituting another hospital.
    """
    target_name = (client_name or "").strip()
    if env_data_path:
        path = Path(env_data_path)
        if path.is_absolute():
            candidates = [path.resolve()]
        else:
            candidates = [
                (Path.cwd() / path).resolve(),
                (SRC_DIR / path).resolve(),
                (FEDERATED_HEALTHCARE_DIR / path).resolve(),
                (DATA_DIR / path).resolve(),
            ]

        candidate = next((item for item in candidates if item.exists()), None)
        if candidate is None:
            raise FileNotFoundError(
                f"Configured DATA_PATH does not exist: {env_data_path}"
            )
        if not candidate.is_dir():
            raise NotADirectoryError(f"Configured DATA_PATH is not a directory: {candidate}")

        known_hospitals = {"hospitala", "hospitalb", "hospitalc"}
        normalized_target = "".join(char for char in target_name.lower() if char.isalnum())
        normalized_path = "".join(
            char for char in candidate.name.lower() if char.isalnum()
        )
        if (
            normalized_target in known_hospitals
            and normalized_path in known_hospitals
            and normalized_target != normalized_path
        ):
            raise ValueError(
                f"DATA_PATH {candidate} does not match client {client_name}."
            )
        return candidate

    if not target_name:
        raise ValueError("A client name or explicit DATA_PATH is required.")

    matches = [
        path
        for path in DATA_DIR.iterdir()
        if path.is_dir() and path.name.casefold() == target_name.casefold()
    ] if DATA_DIR.is_dir() else []
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Dataset for client {client_name!r} was not found uniquely under {DATA_DIR}."
        )
    return matches[0]
