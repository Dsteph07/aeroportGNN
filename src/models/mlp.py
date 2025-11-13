import torch.nn as nn

class MLPRegressor(nn.Module):
    """
    Baseline MLP: ne regarde QUE les features de nœud (x).
    Ignore edge_index et country_idx (compat signature).
    Sort un scalaire: log1p(population).
    """
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, edge_index=None, country_idx=None):
        out = self.net(x)
        return out.squeeze(-1) 
