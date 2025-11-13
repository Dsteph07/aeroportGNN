# src/preprocess.py
from typing import Dict
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import from_networkx
from sklearn.preprocessing import StandardScaler
from dataclasses import dataclass
from pathlib import Path
import networkx as nx
from .config import GRAPHML_PATH, DEVICE, TRAIN_RATIO, VAL_RATIO, SEED

@dataclass
class PygDataBundle:
    data: "torch_geometric.data.Data"
    node_df: pd.DataFrame
    country_index_map: Dict[str, int]

def _safe_float(x):
    """Convertit en float en conservant les NaN quand la valeur est absente/invalide."""
    try:
        if x is None:
            return np.nan
        if isinstance(x, str) and x.strip() == "":
            return np.nan
        return float(x)
    except Exception:
        return np.nan

def build_pyg_from_nx(G) -> PygDataBundle:
    """
    Convertit un graph NetworkX en objet PyTorch Geometric Data.
    """
    # 1) Copie et coercition des types utiles
    G2 = G.copy()
    for _, d in G2.nodes(data=True):
        d["lat"] = _safe_float(d.get("lat"))
        d["lon"] = _safe_float(d.get("lon"))
        d["population"] = _safe_float(d.get("population"))
        d["country"] = (d.get("country") or "UNKNOWN")

    # 2) Index pays (pour embedding)
    countries = [d["country"] for _, d in G2.nodes(data=True)]
    uniq = pd.Index(pd.Series(countries).astype("category").cat.categories)
    country_to_idx = {c: i for i, c in enumerate(uniq)}
    for _, d in G2.nodes(data=True):
        d["country_idx"] = int(country_to_idx.get(d["country"], 0))

    # 3) Conversion PyG (edge_index, + attributs par nom)
    data = from_networkx(G2)

    # 4) Features continues: lat/lon -> standardisation (on remplace NaN par 0 avant fit)
    lat_arr = np.array(data.lat, dtype=np.float32)
    lon_arr = np.array(data.lon, dtype=np.float32)

    # Imputation simple pour le fit du scaler (0), puis standardisation
    latlon = np.column_stack([
        np.nan_to_num(lat_arr, nan=0.0),
        np.nan_to_num(lon_arr, nan=0.0),
    ]).astype(np.float32)

    scaler = StandardScaler()
    latlon_std = scaler.fit_transform(latlon).astype(np.float32)
    lat_std = torch.from_numpy(latlon_std[:, [0]])
    lon_std = torch.from_numpy(latlon_std[:, [1]])

    # 5) Feature catégorielle (pays) -> index pour embedding
    country_idx = torch.tensor(np.array(data.country_idx), dtype=torch.long)

    # 6) Matrice X = [lat_std, lon_std]
    x = torch.cat([lat_std, lon_std], dim=1)  # [N, 2]
    data.x = x
    data.country_idx = country_idx

    # 7) Cible: population en float32 avec NaN conservés
    pop_arr = pd.to_numeric(np.array(data.population), errors="coerce").astype(np.float32)
    y = torch.from_numpy(pop_arr)                   
    data.y = y
    data.y_mask = ~torch.isnan(y)                 

    # 8) DataFrame utile pour reporting et jointures
    node_df = pd.DataFrame({
        "node_id": list(G2.nodes()),
        "city_name": [d.get("city_name", "") for _, d in G2.nodes(data=True)],
        "country": [d.get("country", "") for _, d in G2.nodes(data=True)],
        "country_idx": [d.get("country_idx", 0) for _, d in G2.nodes(data=True)],
        "lat": [d.get("lat") for _, d in G2.nodes(data=True)],
        "lon": [d.get("lon") for _, d in G2.nodes(data=True)],
        "population": [d.get("population") for _, d in G2.nodes(data=True)],
    })

    return PygDataBundle(data=data, node_df=node_df, country_index_map=country_to_idx)

def make_splits(num_nodes: int, mask_known: torch.Tensor, train_ratio=0.7, val_ratio=0.15, seed=42):
    """
    Crée des masques booléens (train/val/test) uniquement sur les nœuds dont la cible est connue 
    """
    rng = np.random.default_rng(seed)
    idx_all = np.arange(num_nodes)
    idx_known = idx_all[mask_known.cpu().numpy()]

    rng.shuffle(idx_known)
    n_train = int(len(idx_known) * train_ratio)
    n_val = int(len(idx_known) * val_ratio)
    train_idx = idx_known[:n_train]
    val_idx = idx_known[n_train:n_train + n_val]
    test_idx = idx_known[n_train + n_val:]

    train_mask = torch.zeros(num_nodes, dtype=torch.bool); train_mask[train_idx] = True
    val_mask   = torch.zeros(num_nodes, dtype=torch.bool); val_mask[val_idx]   = True
    test_mask  = torch.zeros(num_nodes, dtype=torch.bool); test_mask[test_idx] = True

    return train_mask, val_mask, test_mask


## 


def load_graphml(path: Path) -> nx.Graph:
    if not path.exists():
        raise FileNotFoundError(f"GraphML introuvable: {path}")
    G = nx.read_graphml(path)
    
    if G.is_directed():
        G = G.to_undirected()
    return G


def prepare_data():
    G = load_graphml(GRAPHML_PATH)
    bundle = build_pyg_from_nx(G)
    data = bundle.data.to(torch.device(DEVICE))
    return bundle, data

def make_masks(data):
    return make_splits(
        num_nodes=data.num_nodes,
        mask_known=data.y_mask,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        seed=SEED
    )

def compute_targets(data, train_mask):
    y = data.y.clone()
    data.y_log = torch.where(torch.isnan(y), y, torch.log1p(torch.clamp(y, min=0)))
    train_known = (train_mask & data.y_mask)
    y_log_train = data.y_log[train_known]
    valid_y = y_log_train[~torch.isnan(y_log_train)]
    y_log_mean = valid_y.mean()
    y_log_std = valid_y.std() + 1e-8
    data.y_log_z = (data.y_log - y_log_mean) / y_log_std
    return y_log_mean, y_log_std
