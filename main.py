from src.config import OutputPaths, TOPK, ABS_THRESH, REL_THRESH
from src.experiments import run_grid, evaluate_grid_with_reference

def main():
    paths = OutputPaths()

    grid = {
        "kind":      ["gcn", "mlp"],
        "loss_mode": ["raw", "log", "logz"],
        "agg_mode":  ["gcn", "sage_mean", "sage_sum", "gcn_sum"], 
        "hidden":    [64, 128],
        "dropout":   [0.1],
    }

    # 1) on lance tout le grid et on obtient un CSV de récap 
    df = run_grid(grid, paths, seed=42, topk=TOPK)

    # 2) on construit la référence Wikidata à partir de l’union des topK et on mesure Precision
    df_full = evaluate_grid_with_reference(df, paths, topk=TOPK,
                                           abs_thresh=ABS_THRESH, rel_thresh=REL_THRESH)

    # 3) trier et afficher 
    best = df_full.sort_values(["precision_at_k", "val_rmse"], ascending=[False, True]).head(10)
    print("\nTOP méthodes (par Precision@K puis RMSE) :")
    print(best[["model","loss_mode","agg_mode","hidden","dropout","precision_at_k","hits","k","val_rmse","time_sec"]]
          .to_string(index=False))

if __name__ == "__main__":
    main()
