# src/models/gcn.py
import torch
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.utils import add_self_loops

class GCNRegressor(nn.Module):
    """
    Regressseur avec choix d’agrégation:
      - mode='gcn'       -> GCNConv (normalisation spectrale, ~moyenne normalisée)
      - mode='gcn_sum'   -> GCNConv sans normalisation (somme brute)
      - mode='sage_mean' -> SAGEConv(aggr='mean')
      - mode='sage_sum'  -> SAGEConv(aggr='sum')
    """
    def __init__(self, in_dim=2, country_vocab_size=500, country_emb_dim=8,
                 hidden=64, dropout=0.2, mode: str = "gcn"):
        super().__init__()
        assert mode in {"gcn", "gcn_sum", "sage_mean", "sage_sum"}
        self.mode = mode

        self.country_emb = nn.Embedding(country_vocab_size, country_emb_dim)
        Cin = in_dim + country_emb_dim

        if mode == "gcn":
            # Normalisation standard (moyenne normalisée), self-loops internes OK
            self.conv1 = GCNConv(Cin, hidden, normalize=True, add_self_loops=True)
            self.conv2 = GCNConv(hidden, hidden, normalize=True, add_self_loops=True)

        elif mode == "gcn_sum":
            # Somme brute: pas de normalisation. IMPORTANT:
            #  - add_self_loops doit être False ici 
            #  - si on veut des self-loops, on les ajoute à la main dans forward()
            self.conv1 = GCNConv(Cin, hidden, normalize=False, add_self_loops=False)
            self.conv2 = GCNConv(hidden, hidden, normalize=False, add_self_loops=False)

        elif mode == "sage_mean":
            self.conv1 = SAGEConv(Cin, hidden, aggr="mean")
            self.conv2 = SAGEConv(hidden, hidden, aggr="mean")

        else:  # "sage_sum"
            self.conv1 = SAGEConv(Cin, hidden, aggr="sum")
            self.conv2 = SAGEConv(hidden, hidden, aggr="sum")

        self.reg = nn.Linear(hidden, 1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def _maybe_add_self_loops(self, edge_index, num_nodes):
        # Pour gcn_sum : on ajoute les self-loops manuellement si on en veut
        if self.mode == "gcn_sum":
            edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        return edge_index

    def forward(self, x, edge_index, country_idx):
        ce = self.country_emb(country_idx)
        h = torch.cat([x, ce], dim=1)

        if self.mode.startswith("gcn"):
            ei1 = self._maybe_add_self_loops(edge_index, num_nodes=x.size(0))
            h = self.conv1(h, ei1); h = self.act(h); h = self.drop(h)
            ei2 = self._maybe_add_self_loops(edge_index, num_nodes=x.size(0))
            h = self.conv2(h, ei2); h = self.act(h); h = self.drop(h)
        else:
            # SAGE: pas besoin de gérer les self-loops, c’est un message passing explicite
            h = self.conv1(h, edge_index); h = self.act(h); h = self.drop(h)
            h = self.conv2(h, edge_index); h = self.act(h); h = self.drop(h)

        out = self.reg(h).squeeze(-1)
        return out
