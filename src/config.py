import csv
from pathlib import Path

# Racine du projet
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Dossiers principaux
DATA_DIR = PROJECT_DIR / "data" / "mvtec_ad"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
RESULTS_DIR = PROJECT_DIR / "results"
NOTEBOOKS_DIR = PROJECT_DIR / "notebooks"

# Catégories
CATEGORIES = ["bottle", "grid", "toothbrush"]

# Paramètres communs
IMAGE_SIZE = 224
SEED = 42
CORESET_RATIO = 0.10
ALPHA = 0.05


def get_split_images(split_name, splits_path, project_dir=PROJECT_DIR):
    """Résout les chemins de la partition depuis le CSV fourni."""
    project_dir = Path(project_dir).resolve()
    with Path(splits_path).open(encoding="utf-8-sig", newline="") as file:
        return [
            project_dir / row["path"]
            for row in csv.DictReader(file)
            if row["split"] == split_name
        ]
