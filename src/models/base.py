import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger # Import explicitly
from abc import ABC, abstractmethod
import numpy as np
import wandb 

class BaseMoleculeModel(pl.LightningModule, ABC):
    """
    Base class for all molecule models. 
    Implements Balanced Multi-Task Loss to handle ADME data sparsity.
    """
    
    def __init__(self, num_node_features, num_tasks=9, lr=0.001, loss_type="huber", task_names=None, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_node_features = num_node_features
        self.num_tasks = num_tasks
        self.lr = lr
        self.loss_type = loss_type
        
        if task_names is None:
            self.task_names = [f"task_{i}" for i in range(num_tasks)]
        else:
            self.task_names = task_names
        
        self.test_predictions = []
        self.test_targets = []
    
    @abstractmethod
    def forward(self, data):
        pass
    
    def _compute_loss(self, preds, targets):
        total_loss = 0.0
        valid_tasks = 0
        
        for i in range(self.num_tasks):
            task_pred = preds[:, i]
            task_target = targets[:, i]
            mask = ~torch.isnan(task_target)
            
            if mask.sum() > 0:
                valid_pred = task_pred[mask]
                valid_target = task_target[mask]
                
                if self.loss_type == "mse":
                    task_loss = F.mse_loss(valid_pred, valid_target)
                elif self.loss_type == "huber":
                    task_loss = F.huber_loss(valid_pred, valid_target, delta=1.0)
                elif self.loss_type == "mae":
                    task_loss = F.l1_loss(valid_pred, valid_target)
                else:
                    raise ValueError(f"Unknown loss type: {self.loss_type}")
                
                total_loss += task_loss
                valid_tasks += 1
        
        if valid_tasks == 0:
            return torch.tensor(0.0, device=preds.device, requires_grad=True)
            
        return total_loss / valid_tasks
    
    def training_step(self, batch, batch_idx):
        preds = self(batch)
        loss = self._compute_loss(preds, batch.y)
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, 
                batch_size=batch.num_graphs, prog_bar=True)
        
        with torch.no_grad():
            for i, name in enumerate(self.task_names):
                task_target = batch.y[:, i]
                mask = ~torch.isnan(task_target)
                if mask.sum() > 0:
                    task_mse = F.mse_loss(preds[mask, i], task_target[mask])
                    self.log(f"train_loss/{name}", task_mse, batch_size=batch.num_graphs)
                    
        return loss
    
    def validation_step(self, batch, batch_idx):
        preds = self(batch)
        loss = self._compute_loss(preds, batch.y)
        self.log('val_loss', loss, prog_bar=True, batch_size=batch.num_graphs, sync_dist=True)
        
        for task_idx in range(self.num_tasks):
            task_preds = preds[:, task_idx]
            task_targets = batch.y[:, task_idx]
            mask = ~torch.isnan(task_targets)
            
            if mask.sum() > 0:
                task_mae = F.l1_loss(task_preds[mask], task_targets[mask])
                self.log(f'val_mae_{self.task_names[task_idx]}', task_mae, 
                        batch_size=batch.num_graphs, sync_dist=True)
        return preds, batch.y
    
    def test_step(self, batch, batch_idx):
        preds = self(batch)
        loss = self._compute_loss(preds, batch.y)
        
        self.test_predictions.append(preds.cpu().numpy())
        self.test_targets.append(batch.y.cpu().numpy())
        
        self.log('test_loss', loss, batch_size=batch.num_graphs, sync_dist=True)
        
        for task_idx in range(self.num_tasks):
            task_preds = preds[:, task_idx]
            task_targets = batch.y[:, task_idx]
            mask = ~torch.isnan(task_targets)
            
            if mask.sum() > 0:
                task_mae = F.l1_loss(task_preds[mask], task_targets[mask])
                task_mse = F.mse_loss(task_preds[mask], task_targets[mask])
                self.log(f'test_mae_{self.task_names[task_idx]}', task_mae, 
                        batch_size=batch.num_graphs, sync_dist=True)
                self.log(f'test_mse_{self.task_names[task_idx]}', task_mse, 
                        batch_size=batch.num_graphs, sync_dist=True)
        return preds, batch.y
    
    def on_test_epoch_end(self):
        if len(self.test_predictions) > 0:
            all_preds = np.concatenate(self.test_predictions, axis=0)
            all_targets = np.concatenate(self.test_targets, axis=0)
            
            columns = []
            for name in self.task_names:
                columns.append(f"pred_{name}")
                columns.append(f"true_{name}")
            
            pred_table = wandb.Table(columns=columns)
            
            for i in range(min(100, len(all_preds))):
                row = []
                for t in range(self.num_tasks):
                    row.append(all_preds[i, t])
                    row.append(all_targets[i, t])
                pred_table.add_data(*row)
            
            # FIX: Explicit check using imported class
            if isinstance(self.logger, WandbLogger):
                self.logger.experiment.log({"test_predictions": pred_table})
            
            self.test_predictions.clear()
            self.test_targets.clear()
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)