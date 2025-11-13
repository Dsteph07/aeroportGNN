import torch
from .config import LR, WEIGHT_DECAY, EPOCHS, LOG_EVERY, EARLY_STOPPING_PATIENCE
from .utils import masked_mae, masked_rmse

def train_and_validate(model, data, train_mask, val_mask, y_log_mean, y_log_std, loss_mode="logz"):
    assert loss_mode in {"logz", "log", "raw"}
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val, best_state, patience = float("inf"), None, 0
    cap_hi = float(torch.clamp(y_log_mean + 3.0 * y_log_std, 0.0, 18.0))

    for epoch in range(1, EPOCHS + 1):
        model.train(); opt.zero_grad()
        pred_log = model(data.x, data.edge_index, getattr(data, "country_idx", None))

        if loss_mode == "logz":
            train_loss = masked_rmse((pred_log - y_log_mean) / y_log_std, data.y_log_z, train_mask & data.y_mask)
        elif loss_mode == "log":
            train_loss = masked_rmse(pred_log, data.y_log, train_mask & data.y_mask)
        else:
            pred_pop = torch.expm1(torch.clamp(pred_log, 0.0, cap_hi))
            train_loss = masked_rmse(pred_pop, data.y, train_mask & data.y_mask)

        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            plv = model(data.x, data.edge_index, getattr(data, "country_idx", None))
            if loss_mode == "logz":
                val_es = masked_rmse((plv - y_log_mean) / y_log_std, data.y_log_z, val_mask & data.y_mask)
            elif loss_mode == "log":
                val_es = masked_rmse(plv, data.y_log, val_mask & data.y_mask)
            else:
                val_es = masked_rmse(torch.expm1(torch.clamp(plv, 0.0, cap_hi)), data.y, val_mask & data.y_mask)

            y_pred_val = torch.expm1(torch.clamp(plv, 0.0, cap_hi))
            val_rmse_real = masked_rmse(y_pred_val, data.y, val_mask & data.y_mask)
            val_mae_real  = masked_mae(y_pred_val, data.y, val_mask & data.y_mask)

        if val_es.item() < best_val:
            best_val = val_es.item()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOPPING_PATIENCE:
                print(f"arly stopping ({EARLY_STOPPING_PATIENCE})."); break

        if epoch % LOG_EVERY == 0 or epoch == 1:
            print(f"[{epoch:03d}] train_{loss_mode}={train_loss.item():.4f}  "
                  f"val_{loss_mode}={val_es.item():.4f}  "
                  f"val_rmse={val_rmse_real.item():.0f}  val_mae={val_mae_real.item():.0f}")

    if best_state is not None: model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        plv = model(data.x, data.edge_index, getattr(data, "country_idx", None))
        y_pred_val = torch.expm1(torch.clamp(plv, 0.0, cap_hi))
        val_rmse_real = masked_rmse(y_pred_val, data.y, val_mask & data.y_mask)
        val_mae_real  = masked_mae(y_pred_val, data.y, val_mask & data.y_mask)
    return model, best_val, val_rmse_real.item(), val_mae_real.item()

@torch.no_grad()
def infer_population(model, data, y_log_mean, y_log_std):
    cap_hi = float(torch.clamp(y_log_mean + 3.0 * y_log_std, 0.0, 18.0))
    y_pred_log = model(data.x, data.edge_index, getattr(data, "country_idx", None))
    return torch.expm1(torch.clamp(y_pred_log, 0.0, cap_hi)).detach().cpu().numpy()
