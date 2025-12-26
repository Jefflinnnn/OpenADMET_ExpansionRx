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
torch.serialization.add_safe_globals([DictConfig, ListConfig])


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # 1. Initialize Logger
    wandb_logger = WandbLogger(
        project=cfg.wandb.project,
        name=cfg.wandb.run_name,
        entity=cfg.wandb.entity if cfg.wandb.entity aelse None, 
        config=OmegaConf.to_container(cfg, resolve=True),
        log_model="all",
        save_dir=Path(cfg.paths.wandb_dir) if hasattr(cfg.paths, 'wandb_dir') else None
    )
    
    # 2. Initialize Featurizer (Ensure edges are on!)
    featurizer = MoleculeFeaturizer(
        featurizer_type=cfg.featurizer.type,
        use_edges=cfg.featurizer.use_edges 
    )
    
    # 3. Initialize DataModule
    # Note: log_exclude_columns is removed as we now handle transforms internally based on task type
    data_module = MoleculeDataModule(
        train_path=Path(cfg.paths.training) / 'train.csv',
        val_path=Path(cfg.paths.validation) / 'validation.csv',
        test_path=Path(cfg.paths.blind_test) / 'test.csv',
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
    checkpoint_callback = ModelCheckpoint(
        dirpath=Path(cfg.paths.checkpoints),
        monitor='val_loss',
        mode='min',
        filename='epoch_{epoch:02d}-val_loss_{val_loss:.4f}',
        save_last=True,
    )
    
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        mode='min',
        patience=cfg.training.early_stopping_patience,
        min_delta=cfg.training.early_stopping_min_delta,
        verbose=True
    )
    
    # 7. Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=cfg.training.accelerator,
        gradient_clip_val=cfg.training.gradient_clip_val,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        devices=cfg.training.devices,
        logger=wandb_logger,
        callbacks=[checkpoint_callback, lr_monitor, early_stopping],
        log_every_n_steps=cfg.training.log_every_n_steps,
    )
    
    # 8. Train
    trainer.fit(model, data_module)
    
    # 9. Test
    # This runs the test loop on the best checkpoint automatically.
    # It triggers `on_test_epoch_end` in base.py to log the prediction table to WandB.
    if data_module.test_dataset:
        trainer.test(model, datamodule=data_module, ckpt_path="best")
    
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