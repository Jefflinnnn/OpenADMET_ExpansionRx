import marimo

__generated_with = "0.18.3"
app = marimo.App()


@app.cell
def _():
    # imports
    import pandas as pd
    from pathlib import Path
    import deepchem as dc

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pytorch_lightning as pl
    from torch_geometric.nn import GCNConv, global_mean_pool

    data = Path.cwd().parent/'data/02_splits/temporal/training/train.csv'
    data
    return F, GCNConv, data, dc, global_mean_pool, nn, pd, pl, torch


@app.cell
def _(data, pd):
    training = pd.read_csv(data)
    training
    return (training,)


@app.cell
def _():
    # XGBoost Benchmark

    return


@app.cell
def _(dc, training):
    # Featurizer 

    featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=True)
    out = featurizer.featurize(training['SMILES'].to_list())
    out

    return


@app.cell
def _(F, GCNConv, global_mean_pool, nn, pl, torch):
    class MultiTaskMoleculeModel(pl.LightningModule):
        def __init__(self, num_node_features, num_tasks = 9, lr = 0.001):
            super().__init__()
            self.save_hyperparameters()

            # Encoder 
            self.conv1 = GCNConv(num_node_features, 64)
            self.conv2 = GCNConv(64, 128)
            self.fc_hidden = nn.Linear(128, 64)
        
            # Readout layer 
            # Output is size (batch_size, num_tasks)
            self.head = nn.Linear(64, num_tasks)

        def forward(self, data):
            x, edge_index, batch = data.x, data.edge_index, data.batch
        
            # Graph convolutions
            x = F.relu(self.conv1(x, edge_index))
            x = F.relu(self.conv2(x, edge_index))
        
            # Global pooling (mean) to get 1 vector per molecule
            x = global_mean_pool(x, batch)
        
            # Dense layers
            x = F.relu(self.fc_hidden(x))
            return self.head(x)
    
        def masked_mse_loss(self, preds, targets):
            """
            Custom loss that ignores NaNs in the target labels.
            """
            # Create a mask of valid (non-NaN) targets
            mask = ~torch.isnan(targets)

            valid_preds = preds[mask]
            valid_targets = targets[mask]
        
            # Only calculate loss where we have ground truth
            # We clamp small errors to avoid instability if needed, though usually not required for MSE
            loss = F.mse_loss(valid_preds, valid_targets)
            return loss
    
        def masked_huber_loss(self, preds, targets):
            """
            Custom loss that ignores NaNs in the target labels. Huber Loss (Smooth L1) is robust to outliers 
            and stable near zero.
            """
            # Create a mask of valid (non-NaN) targets
            mask = ~torch.isnan(targets)
    
            valid_preds = preds[mask]
            valid_targets = targets[mask]
        
            loss = F.huber_loss(valid_preds, valid_targets, reduction='mean', delta=1.0)
            return loss
    
    
        def training_step(self, batch, batch_idx):
            # Forward pass
            preds = self(batch)
        
            # Calculate masked loss
            loss = self.masked_mse_loss(preds, batch.y)
        
            # Log to W&B
            self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=batch.num_graphs)
            return loss
    
        def validation_step(self, batch, batch_idx):
            preds = self(batch)
            loss = self.masked_mse_loss(preds, batch.y)
            self.log('val_loss', loss, prog_bar=True, batch_size=batch.num_graphs)
            return preds, batch.y


    return (MultiTaskMoleculeModel,)


@app.cell
def _(pl, torch):
    from torch_geometric.data.lightning import LightningNodeData
    from torch_geometric.data import DataLoader
    from sklearn.preprocessing import StandardScaler
    import numpy as np

    class MoleculeDataModule(pl.LightningDataModule):
        def __init__(self, dataset, batch_size=32):
            super().__init__()
            self.dataset = dataset
            self.batch_size = batch_size
            self.scaler = StandardScaler()
            self.log_transformed = False

        def setup(self, stage=None):
            # 1. Split data
            # (Assuming you have a standard split function)
            train_idx, val_idx = ... 
            self.train_data = self.dataset[train_idx]
            self.val_data = self.dataset[val_idx]

            # 2. Fit Scaler ONLY on Training Data
            # Extract all targets into a numpy array
            y_train = torch.cat([data.y for data in self.train_data], dim=0).numpy()
        
            # OPTIONAL: Log transform first (if data is highly skewed like solubility/IC50)
            # Handle NaNs temporarily for fitting
            y_train_clean = np.nan_to_num(y_train, nan=np.nanmean(y_train))
        
            # Fit the Z-scaler
            self.scaler.fit(y_train_clean)
        
            # 3. Transform the dataset targets
            # This updates the .y attributes in-place or creates a wrapper
            self._apply_scaling(self.train_data)
            self._apply_scaling(self.val_data)

        def _apply_scaling(self, dataset):
            for data in dataset:
                y_np = data.y.numpy().reshape(1, -1)
                # Scaling handles NaNs gracefully (ignores them or propagates them)
                # Note: StandardScaler usually needs non-NaNs, so you might strictly 
                # only scale valid entries or mask them.
                # Simple approach: Scale everything, let NaNs propagate, our Loss ignores them.
                data.y = torch.tensor(self.scaler.transform(y_np), dtype=torch.float)

        def inverse_transform_preds(self, preds_tensor):
            """Helper to un-scale predictions for visualization"""
            preds_np = preds_tensor.cpu().numpy()
            return self.scaler.inverse_transform(preds_np)

        def train_dataloader(self):
            return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True, num_workers = 0)

        def val_dataloader(self):
            return DataLoader(self.val_data, batch_size=self.batch_size, num_workers = 0)
    return (MoleculeDataModule,)


@app.cell
def _(
    MoleculeDataModule,
    MultiTaskMoleculeModel,
    my_deepchem_or_pyg_dataset,
    pl,
):
    from pytorch_lightning.loggers import WandbLogger
    import wandb

    # 1. Init W&B Logger
    wandb_logger = WandbLogger(project="adme-multitask", log_model="all")

    # 2. Init Data and Model
    data_module = MoleculeDataModule(dataset=my_deepchem_or_pyg_dataset)
    model = MultiTaskMoleculeModel(num_node_features=30, num_tasks=9)

    # 3. Trainer
    trainer = pl.Trainer(
        max_epochs=50,
        accelerator="mps",
        devices=1,
        logger=wandb_logger,  # Connects W&B
    )

    # 4. Train
    trainer.fit(model, data_module)

    # 5. Visualize Predictions (Post-Training)
    # Get a batch of validation data
    val_batch = next(iter(data_module.val_dataloader()))
    preds = model(val_batch)

    # Unscale for human-readable plots
    real_preds = data_module.inverse_transform_preds(preds)
    wandb.log({"prediction_table": wandb.Table(data=real_preds, columns=[f"Task {i}" for i in range(9)])})
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
