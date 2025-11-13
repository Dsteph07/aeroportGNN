from __future__ import annotations
import time
from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import torch

from .config import OutputPaths, TOPK, ABS_THRESH, REL_THRESH
from .utils import set_seed, evaluate_detection, export_anomalies
from .train import train_and_validate, infer_population
from .preprocess_data import prepare_data, make_masks, compute_targets
from .models.gcn import GCNRegressor
from .models.mlp import MLPRegressor
from .wikival import build_reference_from_candidates

# ----------------------------- helpers -----------------------------

def _count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def _build_model(kind: str, in_dim: int, country_vocab_size: int,
                 hidden: int, dropout: float, agg_mode: str | None):
    if kind == "mlp":
        return MLPRegressor(in_dim=in_dim)
    elif kind == "gcn":
        return GCNRegressor(
            in_dim=in_dim,
            country_vocab_size=country_vocab_size,
            country_emb_dim=8,
            hidden=hidden,
            dropout=dropout,
            mode=agg_mode or "gcn",
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")

@dataclass
class ExpConfig:
    kind: str            # 'gcn' | 'mlp'
    loss_mode: str       # 'raw' | 'log' | 'logz'
    agg_mode: str | None # 'gcn' | 'sage_mean' | 'sage_sum' | 'gcn_sum' (si gcn)
    hidden: int          # 64, 128...
    dropout: float       # 0.0, 0.1, 0.2...

# ----------------------------- core run -----------------------------

def run_single_experiment(cfg: ExpConfig, paths: OutputPaths, seed: int = 42, topk: int = TOPK) -> dict:
    """Exécute ENTIEREMENT une combinaison et renvoie un dict (sera concaténé en DataFrame)."""
    set_seed(seed)
    t0 = time.time()

    bundle, data = prepare_data()
    train_mask, val_mask, _ = make_masks(data)
    y_log_mean, y_log_std = compute_targets(data, train_mask)

    model = _build_model(
        kind=cfg.kind,
        in_dim=data.x.size(1),
        country_vocab_size=len(bundle.country_index_map),
        hidden=cfg.hidden,
        dropout=cfg.dropout,
        agg_mode=cfg.agg_mode,
    )

    model, val_es, val_rmse, val_mae = train_and_validate(
        model, data, train_mask, val_mask, y_log_mean, y_log_std, loss_mode=cfg.loss_mode
    )

    y_pred = infer_population(model, data, y_log_mean, y_log_std)
    y_true = data.y.detach().cpu().numpy()
    name = f"{cfg.kind}_{cfg.loss_mode}" + (f"_{cfg.agg_mode}" if cfg.kind=='gcn' and cfg.agg_mode else "")
    csv_path = export_anomalies(name, bundle, y_true, y_pred, k=topk, paths=paths)

    dt = time.time() - t0
    return {
        "model": cfg.kind,
        "loss_mode": cfg.loss_mode,
        "agg_mode": cfg.agg_mode if cfg.kind == "gcn" else None,
        "hidden": cfg.hidden,
        "dropout": cfg.dropout,
        "params": _count_parameters(model),
        "val_es": float(val_es),
        "val_rmse": float(val_rmse),
        "val_mae": float(val_mae),
        "csv": str(csv_path),
        "time_sec": round(dt, 2),
        "seed": seed,
    }

def run_grid(grid: dict, paths: OutputPaths, seed: int = 42, topk: int = TOPK) -> pd.DataFrame:
    """
    grid: dict avec clés parmi:
      - kind: ['gcn','mlp']
      - loss_mode: ['raw','log','logz']
      - agg_mode: ['gcn','sage_mean','sage_sum','gcn_sum'] (ignoré pour mlp)
      - hidden: [64,128,...]
      - dropout: [0.0, 0.1, 0.2]
    """
    kinds      = grid.get("kind",      ["gcn"])
    loss_modes = grid.get("loss_mode", ["logz"])
    agg_modes  = grid.get("agg_mode",  ["gcn"])   # ne s’applique qu’à gcn
    hiddens    = grid.get("hidden",    [128])
    dropouts   = grid.get("dropout",   [0.1])

    rows = []
    for kind in kinds:
        for loss_mode in loss_modes:
            for hidden in hiddens:
                for dropout in dropouts:
                    # si MLP: une seule valeur de agg_mode = None
                    if kind == "mlp":
                        cfg = ExpConfig(kind, loss_mode, None, hidden, dropout)
                        rows.append(run_single_experiment(cfg, paths, seed=seed, topk=topk))
                    else:
                        for agg in agg_modes:
                            cfg = ExpConfig(kind, loss_mode, agg, hidden, dropout)
                            rows.append(run_single_experiment(cfg, paths, seed=seed, topk=topk))

    df = pd.DataFrame(rows)
    # enregistre un récap global
    out = paths.artifacts / "experiments_summary.csv"
    df.to_csv(out, index=False)
    print(f"\nRécap expériences → {out}")
    return df

def evaluate_grid_with_reference(df: pd.DataFrame, paths: OutputPaths,
                                 topk: int = TOPK,
                                 abs_thresh: float = ABS_THRESH,
                                 rel_thresh: float = REL_THRESH) -> pd.DataFrame:
    """
    Construit la référence Wikidata à partir de l’UNION des CSV des expériences,
    calcule Precision pour chaque expérience, sauvegarde plots + CSV.
    """
    # union des CSV
    pred_paths = { _row_name(r): Path(r["csv"]) for _, r in df.iterrows() }

    reference_csv = build_reference_from_candidates(
        csv_paths=pred_paths.values(),
        k=topk, abs_thresh=abs_thresh, rel_thresh=rel_thresh,
        out_path=paths.reference_csv()
    )
    print(f"Référence construite → {reference_csv}")

    # PrecisionK
    df_prec = evaluate_detection(pred_paths, reference_csv, k=topk, paths=paths)
    # On merge avec les métriques val_rmse/val_mae si besoin
    merged = pd.merge(
        df, df_prec.rename(columns={"method":"name"}),
        left_on=df.apply(_row_name, axis=1), right_on="name", how="left"
    ).drop(columns=["name"])
    merged_out = paths.artifacts / "experiments_with_precision.csv"
    merged.to_csv(merged_out, index=False)
    print(f"Récap + Precision@K → {merged_out}")
    return merged

def _row_name(r: pd.Series) -> str:
    """Construit un nom unique 'MODEL (loss)[_agg]' cohérent avec les plots."""
    base = f"{str(r['model']).upper()} ({r['loss_mode']})"
    if r["model"] == "gcn" and pd.notna(r.get("agg_mode")) and r["agg_mode"]:
        base += f" [{r['agg_mode']}]"
    return base
