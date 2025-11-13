from pathlib import Path
import torch
from dataclasses import dataclass

# Racine projet (automatique)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Entrées
DATA_DIR = PROJECT_ROOT / "data"
GRAPHML_PATH = DATA_DIR / "airportsAndCoordAndPop.graphml"

# Sorties (UN SEUL DOSSIER)
OUTPUT_DIR = PROJECT_ROOT / "output"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"
AUTO_VALIDATION_DIR = OUTPUT_DIR / "auto_validation"
CACHE_WIKI_DIR = OUTPUT_DIR / "cache_wiki"
for d in [OUTPUT_DIR, ARTIFACTS_DIR, AUTO_VALIDATION_DIR, CACHE_WIKI_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Entraînement
SEED = 42
EPOCHS = 150
LR = 1e-3
WEIGHT_DECAY = 5e-4
HIDDEN_DIM = 128
DROPOUT = 0.1
EARLY_STOPPING_PATIENCE = 10
LOG_EVERY = 5

TOPK = 40
ABS_THRESH = 5e5
REL_THRESH = 0.30

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Splits
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15


@dataclass
class OutputPaths:
    artifacts: Path = ARTIFACTS_DIR
    auto_validation: Path = AUTO_VALIDATION_DIR
    cache_wiki: Path = CACHE_WIKI_DIR

    def topk_csv(self, name: str, k: int) -> Path:
        return self.artifacts / f"top{k}_node_anomalies_{name}.csv"

    def results_summary_csv(self) -> Path:
        return self.artifacts / "results_summary.csv"

    def results_plot_png(self) -> Path:
        return self.artifacts / "plot.png"

    def precision_csv(self) -> Path:
        return self.artifacts / "precision_at_k.csv"

    def precision_plot_png(self) -> Path:
        return self.artifacts / "precision_at_k.png"

    def reference_csv(self) -> Path:
        return self.auto_validation / "topk_anomalies_verified.csv"
