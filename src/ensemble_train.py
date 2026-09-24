import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pathlib import Path
import wandb
import torch
import numpy as np

import omegaconf
import typing
# This is required because Hydra stores config objects in the checkpoint
torch.serialization.add_safe_globals([DictConfig, ListConfig, omegaconf.base.ContainerMetadata, typing.List])

from src.models import get_model
from src.data.data_module import MoleculeDataModule
from src.models.featurizer import MoleculeFeaturizer

def set_seed(seed: int):
    """Set random seed for reproducibility of a single model."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    pl.seed_everything(seed, workers=True)

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Initialize featurizer (same for all models)
    featurizer = MoleculeFeaturizer(
        featurizer_type=cfg.featurizer.type,
        use_edges=cfg.featurizer.use_edges
    )
    
    # Initialize data module (same for all models)
    data_module = MoleculeDataModule(
        train_path=Path(cfg.paths.training) / 'train.csv',
        val_path=Path(cfg.paths.validation) / 'validation.csv' if cfg.paths.validation else None,
        test_path=Path(cfg.paths.blind_test) / 'test.csv' if cfg.paths.blind_test else None,
        featurizer=featurizer,
        batch_size=cfg.ensemble_training.batch_size,
        target_columns=cfg.training.target_columns,
        log_exclude_columns=cfg.training.log_exclude_columns if hasattr(cfg.training, 'log_exclude_columns') else ["LogD"],
        featurized_cache_dir=Path(cfg.paths.featurized_cache) if hasattr(cfg.paths, 'featurized_cache') else None,
    )
    data_module.setup()
    
    # Get num_node_features from first batch
    sample_batch = next(iter(data_module.train_dataloader()))
    num_node_features = sample_batch.x.shape[1]
    
    # Get model class from config
    ModelClass = get_model(cfg.model.architecture)
    
    # Ensemble directory for all models
    ensemble_dir = Path(cfg.ensemble_training.ensemble_dir)
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    
    # Save artifacts once (same for all models)
    artifacts_dir = ensemble_dir / 'artifacts'
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    featurizer.save(artifacts_dir / 'featurizer.pkl')
    data_module.save_scaler(artifacts_dir / 'scaler.pkl')
    
    # Train 5 models with different seeds
    num_models = cfg.ensemble_training.num_models
    base_seed = cfg.ensemble_training.base_seed
    
    model_paths = []
    
    for model_idx in range(num_models):
        seed = base_seed + model_idx
        print(f"\n{'='*60}")
        print(f"Training Model {model_idx + 1}/{num_models} with seed {seed}")
        print(f"{'='*60}\n")
        
        # Set seed for this model
        set_seed(seed)
        
        # Initialize wandb logger for this model
        wandb_logger = WandbLogger(
            project=cfg.wandb.project,
            name=f"{cfg.wandb.run_name}_ensemble_{model_idx + 1}",
            entity=cfg.wandb.entity if cfg.wandb.entity else None,
            config={
                **OmegaConf.to_container(cfg, resolve=True),
                "ensemble_model_idx": model_idx + 1,
                "seed": seed
            },
            log_model=False,  # Don't log all models to wandb (too many)
            save_dir=Path(cfg.paths.wandb_dir) if hasattr(cfg.paths, 'wandb_dir') else None
        )
        
        # Initialize model (different initialization due to seed)
        model = ModelClass(
            num_node_features=num_node_features,
            num_tasks=len(cfg.training.target_columns),
            lr=cfg.ensemble_training.lr,
            loss_type=cfg.ensemble_training.loss_type,
            **cfg.model.params if hasattr(cfg.model, 'params') else {}
        )
        
        # Model-specific checkpoint directory
        model_checkpoint_dir = ensemble_dir / f"model_{model_idx + 1}"
        model_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Callbacks
        checkpoint_callback = ModelCheckpoint(
            dirpath=model_checkpoint_dir,
            monitor='val_loss',
            mode='min',
            save_top_k=1,  # Only save best model for each ensemble member
            filename='best-{epoch:02d}-{val_loss:.4f}',
            save_last=False,
        )
        
        lr_monitor = LearningRateMonitor(logging_interval='step')
        
        # Trainer
        trainer = pl.Trainer(
            max_epochs=cfg.ensemble_training.max_epochs,
            accelerator=cfg.ensemble_training.accelerator,
            devices=cfg.ensemble_training.devices,
            logger=wandb_logger,
            callbacks=[checkpoint_callback, lr_monitor],
            log_every_n_steps=cfg.ensemble_training.log_every_n_steps,
            enable_progress_bar=True,
        )
        
        # Train
        trainer.fit(model, data_module)
        
        # Save best model path
        if checkpoint_callback.best_model_path:
            model_paths.append(checkpoint_callback.best_model_path)
            print(f"Model {model_idx + 1} saved to: {checkpoint_callback.best_model_path}")
        else:
            print(f"Warning: No checkpoint saved for model {model_idx + 1}")
    
    # Save model paths summary
    model_paths_file = ensemble_dir / 'model_paths.txt'
    with open(model_paths_file, 'w') as f:
        f.write("Ensemble Model Checkpoints:\n")
        f.write("=" * 60 + "\n")
        for idx, path in enumerate(model_paths, 1):
            f.write(f"Model {idx}: {path}\n")
    
    print(f"\n{'='*60}")
    print(f"Ensemble Training Complete!")
    print(f"Trained {len(model_paths)} models")
    print(f"Checkpoints saved in: {ensemble_dir}")
    print(f"Model paths saved to: {model_paths_file}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()