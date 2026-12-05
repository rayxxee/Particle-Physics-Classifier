import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim

from src.models.normalizing_flow.config import NormalizingFlowConfig
from src.utils.logging_config import get_logger

log = get_logger(__name__)

class NFTrainer:
    def __init__(self, config: NormalizingFlowConfig):
        self.config = config

    def train(self, model_wrapper, X_train_bg: np.ndarray, X_val_bg: np.ndarray, X_val_full: np.ndarray, y_val_full: np.ndarray, **kwargs) -> dict[str, Any]:
        """
        Train the Normalizing Flow on background data.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_wrapper._device = device
        
        input_dim = X_train_bg.shape[1]
        net = model_wrapper._build(input_dim).to(device)
        # Fit internal input standardization on background training set
        bg_mean = np.mean(X_train_bg, axis=0).astype(np.float32)
        bg_std = np.clip(np.std(X_train_bg, axis=0), 1e-3, None).astype(np.float32)
        net.x_mean.copy_(torch.from_numpy(bg_mean).to(device))
        net.x_std.copy_(torch.from_numpy(bg_std).to(device))
        model_wrapper._net = net
        
        optimizer = optim.AdamW(
            net.parameters(), 
            lr=self.config.learning_rate, 
            weight_decay=self.config.weight_decay
        )
        
        if self.config.scheduler_name == "cosine":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.epochs)
        else:
            scheduler = None
            
        train_tensor = torch.tensor(X_train_bg, dtype=torch.float32)
        val_tensor = torch.tensor(X_val_bg, dtype=torch.float32)
        
        train_loader = DataLoader(TensorDataset(train_tensor), batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_tensor), batch_size=self.config.batch_size, shuffle=False)
        
        best_val_loss = float('inf')
        best_epoch = 0
        best_state = None
        train_losses: list[float] = []
        val_losses: list[float] = []
        
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            net.train()
            train_loss = 0.0
            for batch in train_loader:
                x = batch[0].to(device)
                optimizer.zero_grad()
                
                log_prob = net.log_prob(x)
                loss = -log_prob.mean()
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item() * x.size(0)
                
            train_loss /= max(len(train_loader.dataset), 1)
            
            if scheduler:
                scheduler.step()
                
            net.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    x = batch[0].to(device)
                    log_prob = net.log_prob(x)
                    loss = -log_prob.mean()
                    val_loss += loss.item() * x.size(0)
                    
            val_loss /= max(len(val_loader.dataset), 1)
            train_losses.append(float(train_loss))
            val_losses.append(float(val_loss))
            
            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                
            if epoch % 10 == 0 or epoch == self.config.epochs - 1:
                log.info(f"Epoch {epoch}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}")

        if best_state is not None:
            net.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Calibrate anomaly min/max bounds on full validation set using 1st/99th percentiles
        net.eval()
        X_val_np = np.asarray(X_val_full, dtype=np.float32)
        y_val_np = np.asarray(y_val_full, dtype=np.float32)
        val_full_tensor = torch.tensor(X_val_np, dtype=torch.float32)
        val_full_loader = DataLoader(TensorDataset(val_full_tensor), batch_size=self.config.batch_size * 2, shuffle=False)
        all_val_lp = []
        with torch.no_grad():
            for batch in val_full_loader:
                lp = net.log_prob(batch[0].to(device))
                all_val_lp.append(lp.cpu().numpy())
        all_val_lp_np = np.concatenate(all_val_lp)
        min_log_prob = float(np.percentile(all_val_lp_np, 1))
        max_log_prob = float(np.percentile(all_val_lp_np, 99))

        from sklearn.metrics import roc_auc_score
        val_auc = 0.5
        if len(np.unique(y_val_np)) > 1:
            norm_scores = np.clip((max_log_prob - all_val_lp_np) / (max_log_prob - min_log_prob + 1e-6), 0.0, 1.0)
            val_auc = float(roc_auc_score(y_val_np, norm_scores))
                
        fit_time_s = time.time() - start_time
        log.info(f"Training completed in {fit_time_s:.2f}s. Best Val Loss: {best_val_loss:.4f} at epoch {best_epoch}, Val AUC: {val_auc:.4f}")
        
        return {
            "fit_time_s": fit_time_s,
            "best_val_loss": best_val_loss,
            "best_val_auc": val_auc,
            "best_epoch": best_epoch,
            "min_log_prob": min_log_prob,
            "max_log_prob": max_log_prob,
            "train_loss": train_losses,
            "val_loss": val_losses,
            "n_epochs_run": len(train_losses),
        }
