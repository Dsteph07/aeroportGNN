import torch
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import numpy as np
from pathlib import Path
import random 
from .config import OutputPaths


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def masked_mae(pred, y, mask):
    diff = (pred - y).abs()
    return (diff[mask]).mean()

def masked_rmse(pred, y, mask):
    diff2 = (pred - y)**2
    return torch.sqrt((diff2[mask]).mean())

def plot_results_summary(df_or_path, save_path: Path = None):
    """
    Affiche et enregistre un barplot comparatif des val_rmse pour chaque modèle / mode.
    """
    # --- chargement ---
    if isinstance(df_or_path, (str, Path)):
        df = pd.read_csv(df_or_path)
    else:
        df = df_or_path.copy()

    # --- tri / mise en forme ---
    df = df.sort_values(by="val_rmse", ascending=True)
    labels = [f"{m.upper()} ({mode})" for m, mode in zip(df["model"], df["loss_mode"])]
    rmse_values = df["val_rmse"].values

    # --- création du graphique ---
    plt.figure(figsize=(8, 5))
    bars = plt.barh(labels, rmse_values)
    plt.xlabel("Validation RMSE (population réelle)")
    plt.title("Comparatif des modèles et traitements de cible")
    plt.grid(axis="x", linestyle="--", alpha=0.6)

    # ajoute les valeurs sur les barres
    for bar, val in zip(bars, rmse_values):
        plt.text(val, bar.get_y() + bar.get_height()/2, f"{val:,.0f}", va="center", ha="left", fontsize=9)

    plt.tight_layout()

    # --- sauvegarde ---
    if save_path is None:
        save_path = ARTIFACTS_DIR / "results_summary_plot.png"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"📈 Graphique comparatif enregistré → {save_path}")

    plt.close()

# ---------- Référence (Wikidata) ----------

def _guess_id_col(df: pd.DataFrame) -> str:
    for c in ["node_id", "id", "index"]:
        if c in df.columns: return c
    # fallback: compose city+country
    if {"city_name","country"}.issubset(df.columns):
        df["__compound_id__"] = df["city_name"].astype(str)+"|"+df["country"].astype(str)
        return "__compound_id__"
    raise ValueError("Impossible de deviner la colonne identifiant (node_id / city_name+country manquants).")

def load_reference_anomalies(reference_csv: Path,
                             abs_thresh: float = 5e5,
                             rel_thresh: float = 0.30) -> set:
    """
    Charge le CSV de validation (issu du notebook Wikidata) et retourne
    l'ensemble des IDs confirmés comme anomalies.
    - si 'anomaly_confirmed' existe: on l'utilise
    - sinon on recalcule via abs_diff_ref / rel_diff_ref ou population_wikidata
    """
    ref = pd.read_csv(reference_csv)
    id_col = _guess_id_col(ref)

    if "anomaly_confirmed" in ref.columns:
        mask = ref["anomaly_confirmed"].astype(bool)
        return set(ref.loc[mask, id_col].tolist())

    # Sinon: on essaie de reconstruire la décision
    for col in ["abs_diff_ref", "rel_diff_ref"]:
        if col not in ref.columns:
            ref[col] = np.nan

    if ref["abs_diff_ref"].isna().all() or ref["rel_diff_ref"].isna().all():
        # tenter de les recomposer si on a population_dataset / population_wikidata
        if {"population_wikidata","population_dataset"}.issubset(ref.columns):
            ref["abs_diff_ref"] = (ref["population_dataset"] - ref["population_wikidata"]).abs()
            ref["rel_diff_ref"] = ref["abs_diff_ref"] / ref["population_wikidata"].replace(0, np.nan)

    mask = (
        (ref["abs_diff_ref"] >= abs_thresh) |
        (ref["rel_diff_ref"] >= rel_thresh)
    )
    return set(ref.loc[mask.fillna(False), id_col].tolist())

# ---------- Évaluation precisionK ----------

def precision_at_k(pred_csv: Path, ref_ids: set, k: int = 25) -> tuple[float,int,int]:
    df = pd.read_csv(pred_csv)
    id_col = _guess_id_col(df)
    top = df.head(k)
    ids = top[id_col].tolist()
    hits = sum(1 for _id in ids if _id in ref_ids)
    k_eff = len(ids)
    prec = hits / k_eff if k_eff > 0 else 0.0
    return prec, hits, k_eff

def evaluate_anomaly_methods(pred_csvs: dict[str, Path],
                             reference_csv: Path,
                             k: int = 25) -> pd.DataFrame:
    ref_ids = load_reference_anomalies(reference_csv)
    rows = []
    for name, path in pred_csvs.items():
        p, h, k_eff = precision_at_k(path, ref_ids, k=k)
        rows.append({"method": name, "k": k_eff, "hits": h, "precision_at_k": p, "csv": str(path)})
    return pd.DataFrame(rows).sort_values("precision_at_k", ascending=False).reset_index(drop=True)

def plot_precision_table(df: pd.DataFrame, save_path: Path | None = None):
    """
    precision par méthode + table imprimée.
    """
    methods = df["method"].tolist()
    vals = df["precision_at_k"].values

    plt.figure(figsize=(7,4))
    bars = plt.barh(methods, vals)
    plt.xlabel("Precision@K (↑)")
    plt.title("Détection d'anomalies : Precision@K par méthode")
    plt.xlim(0, 1)
    for b, v in zip(bars, vals):
        plt.text(v + 0.01, b.get_y()+b.get_height()/2, f"{v:.2f}", va="center")
    plt.tight_layout()

    if save_path is None:
        save_path = Path("artifacts") / "precision_at_k.png"
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"Precision@K enregistré → {save_path}")
    plt.close()

    # aussi afficher la table propre en console
    print("\n=== Precision@K (triée) ===")
    print(df.to_string(index=False))

##

def save_results_summary(rows: list[dict], paths: OutputPaths):
    df = pd.DataFrame(rows)
    out = paths.results_summary_csv()
    df.to_csv(out, index=False)
    print(f"\nRésumé → {out}")
    plot_results_summary(out, save_path=paths.results_plot_png())

def evaluate_detection(preds: dict[str, Path], reference_csv: Path, k: int, paths: OutputPaths) -> pd.DataFrame:
    df_prec = evaluate_anomaly_methods(preds, reference_csv, k=k)
    df_prec.to_csv(paths.precision_csv(), index=False)
    plot_precision_table(df_prec, save_path=paths.precision_plot_png())
    best = df_prec.iloc[0]
    print(f"\nMeilleure méthode (Precision@{int(best['k'])}): "
          f"{best['method']} — {best['precision_at_k']:.2f} ({int(best['hits'])}/{int(best['k'])})")
    return df_prec

def export_anomalies(name: str, bundle, y_true_np, y_pred_np, k: int, paths: OutputPaths):
    known_mask = (~np.isnan(y_true_np))
    idx_known = np.where(known_mask)[0] 

    abs_err = np.abs(y_pred_np[known_mask] - y_true_np[known_mask])
    rel_err = abs_err / (np.abs(y_true_np[known_mask]) + 1e-8)

    node_df_known = bundle.node_df.iloc[idx_known].reset_index(drop=True)
    out = node_df_known.copy()
    out["y_true"] = y_true_np[known_mask]
    out["y_pred"] = y_pred_np[known_mask]
    out["abs_err"] = abs_err
    out["rel_err"] = rel_err

    top = out.sort_values("abs_err", ascending=False).head(k)
    out_csv = paths.topk_csv(name, k)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(out_csv, index=False)
    print(f"\nTop-{k} anomalies → {out_csv}")
    print("\nAperçu Top-10:")
    print(top.head(10).to_string(index=False))
    return out_csv