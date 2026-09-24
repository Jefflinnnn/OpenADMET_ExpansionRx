import hydra
from omegaconf import DictConfig, ListConfig, OmegaConf

import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pathlib import Path
import wandb
import torch 

import conf.structured_config
from src.models import get_model
from src.data.data_module import MoleculeDataModule
from src.models.featurizer import MoleculeFeaturizer
import omegaconf
import typing
torch.serialization.add_safe_globals([
    DictConfig, 
    ListConfig, 
    omegaconf.base.ContainerMetadata, 
    typing.List,
    int,  # Required for PyTorch 2.6+ checkpoint loading
    set,
    frozenset,
])


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # 1. Initialize Logger
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=cfg.wandb.run_name,
        entity=cfg.wandb.entity if cfg.wandb.entity else None, 
        config=OmegaConf.to_container(cfg, resolve=True),
        log_model="all",
        save_dir=Path(cfg.paths.wandb_dir) if hasattr(cfg.paths, 'wandb_dir') else None
    )
    
    # 2. Initialize Featurizer (Ensure edges are on!)
    featurizer = MoleculeFeaturizer(
        featurizer_type=cfg.featurizer.type,
        use_edges=cfg.featurizer.use_edges,
        use_ecfp=cfg.featurizer.use_ecfp if hasattr(cfg.featurizer, 'use_ecfp') else False,
        ecfp_mode=cfg.featurizer.ecfp_mode if hasattr(cfg.featurizer, 'ecfp_mode') else "standard",
        ecfp_bits=cfg.featurizer.ecfp_bits if hasattr(cfg.featurizer, 'ecfp_bits') else 1024,
    )
    
    # 3. Initialize DataModule
    # Note: log_exclude_columns is removed as we now handle transforms internally based on task type
    data_module = MoleculeDataModule(
        train_path=Path(cfg.paths.training) / 'train.csv',
        val_path=Path(cfg.paths.validation) / 'validation.csv' if cfg.paths.validation else None,
        test_path=Path(cfg.paths.blind_test) / 'test.csv' if cfg.paths.blind_test else None,
        featurizer=featurizer,
        batch_size=cfg.training.batch_size,
        target_columns=cfg.training.target_columns,
        featurized_cache_dir=Path(cfg.paths.featurized_cache) if hasattr(cfg.paths, 'featurized_cache') else None,
    )
    
    # 4. Setup & Dimension Inference
    data_module.setup(stage='fit')
    
    # Get feature dimensions from first batch
    sample_batch = next(iter(data_module.train_dataloader()))
    num_node_features = sample_batch.x.shape[1]
    
    # FIX: Extract edge features
    if hasattr(sample_batch, 'edge_attr') and sample_batch.edge_attr is not None:
        num_edge_features = sample_batch.edge_attr.shape[1]
    else:
        num_edge_features = 0
        
    # 5. Initialize Model
    ModelClass = get_model(cfg.model.architecture)
    
    model = ModelClass(
        num_node_features=num_node_features,
        num_edge_features=num_edge_features,
        num_tasks=len(cfg.training.target_columns),
        lr=cfg.training.lr,
        loss_type=cfg.training.loss_type,
        task_names=cfg.training.target_columns,
        **cfg.model.params if hasattr(cfg.model, 'params') else {}
    )
    
    # 6. Callbacks
    
    has_validation = hasattr(cfg.paths, 'validation') and cfg.paths.validation is not None
    
    if has_validation:
        metric_monitor = 'val_loss'
        print("Validation set detected. Monitoring val_loss.")
    else:
        metric_monitor = 'train_loss'
        print("No validation set detected (Full Training). Monitoring train_loss.")

    checkpoint_callback = ModelCheckpoint(
        dirpath=Path(cfg.paths.checkpoints),
        monitor=metric_monitor,
        mode='min',
        filename='epoch_{epoch:02d}-loss_{' + metric_monitor + ':.4f}',
        save_top_k=1, 
        save_last=True,
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    callbacks = [checkpoint_callback, lr_monitor]
    
    if has_validation:
        early_stopping = EarlyStopping(
            monitor='val_loss',
            mode='min',
            patience=cfg.training.early_stopping_patience,
            min_delta=cfg.training.early_stopping_min_delta,
            verbose=True
        )
        callbacks.append(early_stopping)
    
    # 7. Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=cfg.training.accelerator,
        gradient_clip_val=cfg.training.gradient_clip_val,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        devices=cfg.training.devices,
        logger=wandb_logger,
        callbacks=callbacks,
        log_every_n_steps=cfg.training.log_every_n_steps,
        limit_val_batches=None if has_validation else 0,
        num_sanity_val_steps=2 if has_validation else 0,
    )
    
    # 8. Train
    trainer.fit(model, data_module)
    
    # 9. Test / Prediction
    # ---------------------------------------------------------------------------
    # If the test set has targets, we run standard evaluation (MSE/MAE metrics).
    # If the test set is BLIND (no targets), we skip evaluation and just predict.
    # ---------------------------------------------------------------------------
    
    if data_module.test_dataset:
        print(f"\n{'='*40}")
        if checkpoint_callback.best_model_path:
            print(f"Best Model Path: {checkpoint_callback.best_model_path}")
            print(f"Best Validation Loss: {checkpoint_callback.best_model_score}")
        print(f"{'='*40}\n")

        # Check for targets to decide on Evaluation
        has_targets = data_module.test_dataset.targets is not None
        
        if has_targets:
            print("Running evaluation on test set (targets available)...")
            trainer.test(model, datamodule=data_module, ckpt_path="best" if checkpoint_callback.best_model_path else None)
        else:
            print("Skipping evaluation (Blind Test Set detected - no targets).")

        # -----------------------------------------------------------------------
        # Generate Predictions (Always run this for Full/Production mode)
        # -----------------------------------------------------------------------
        print("Generating predictions for test set...")
        
        # Run prediction loop
        predictions_list = trainer.predict(
            model, 
            datamodule=data_module, 
            ckpt_path="best" if checkpoint_callback.best_model_path else None
        )
        # Result is list of batch variables (tensors)
        
        if predictions_list:
            import pandas as pd # Import locally to avoid top-level overhead if not needed
            
            # Concatenate batch results
            all_preds_tensor = torch.cat(predictions_list, dim=0)
            
            # Inverse Transform to original units
            all_preds_numpy = data_module.inverse_transform_predictions(all_preds_tensor)
            
            # Retrieve Metadata
            mol_names = data_module.test_dataset.molecule_names
            target_cols = cfg.training.target_columns
            
            # Create DataFrame
            df_preds = pd.DataFrame(all_preds_numpy, columns=target_cols)
            df_preds.insert(0, "Molecule Name", mol_names)
            
            # Save
            out_dir = Path("data/04_predictions")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "test_predictions.csv"
            
            # Save Predictions
            df_preds.to_csv(out_path, index=False)
            print(f"\n Predictions saved to: {out_path}")
            print(f"   Shape: {df_preds.shape}")
            
            # Save Metadata
            import json
            metadata_path = out_dir / "test_predictions_metadata.json"
            metadata = {
                "checkpoint_path": str(checkpoint_callback.best_model_path),
                "best_loss": float(checkpoint_callback.best_model_score) if checkpoint_callback.best_model_score else None,
                "model_architecture": cfg.model.architecture,
                "dataset_method": cfg.data.method,
                "timestamp": str(cfg.now) if hasattr(cfg, 'now') else None,
                "wandb_run_id": wandb.run.id if wandb.run else None
            }
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=4)
            print(f" Metadata saved to: {metadata_path}")
    
    # 10. Save Artifacts for Inference
    artifacts_dir = Path(cfg.paths.artifacts)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    featurizer.save(artifacts_dir / 'featurizer.pkl')
    data_module.save_state(artifacts_dir / 'scaler.pkl')
    
    # Log artifacts to wandb
    artifact = wandb.Artifact('model_artifacts', type='model')
    artifact.add_file(str(artifacts_dir / 'featurizer.pkl'))
    artifact.add_file(str(artifacts_dir / 'scaler.pkl'))
    
    if checkpoint_callback.best_model_path:
        artifact.add_file(str(checkpoint_callback.best_model_path))
        
    wandb_logger.experiment.log_artifact(artifact)

if __name__ == "__main__":
    main()