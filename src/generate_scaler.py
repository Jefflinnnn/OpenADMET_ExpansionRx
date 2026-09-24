import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import torch
import sys

# Add safe globals just in case imports trigger it
import omegaconf
import typing
torch.serialization.add_safe_globals([DictConfig, typing.List, omegaconf.base.ContainerMetadata])

from src.data.data_module import MoleculeDataModule
from src.models.featurizer import MoleculeFeaturizer
import conf.structured_config

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    print("Initializing Featurizer...")
    featurizer = MoleculeFeaturizer(
        featurizer_type=cfg.featurizer.type,
        use_edges=cfg.featurizer.use_edges 
    )
    
    print("Setting up DataModule to calculate scaler statistics...")
    # We load the data module with the TRAINING data to calculate the correct mean/std
    data_module = MoleculeDataModule(
        train_path=Path(cfg.paths.training) / 'train.csv',
        # No need for validation or test for just fitting the scaler
        featurizer=featurizer,
        batch_size=cfg.training.batch_size,
        target_columns=cfg.training.target_columns,
        featurized_cache_dir=Path(cfg.paths.featurized_cache) if hasattr(cfg.paths, 'featurized_cache') else None,
    )
    
    # This triggers setup('fit'), which calls fit_scalers() internally!
    data_module.setup(stage='fit')
    
    # Define output path
    out_dir = Path("data/04_predictions") # Saving where inference script expects it
    out_dir.mkdir(parents=True, exist_ok=True)
    
    scaler_path = out_dir / "scaler.pkl"
    featurizer_path = out_dir / "featurizer.pkl"
    
    print(f"Saving scaler to {scaler_path}...")
    data_module.save_state(scaler_path)
    
    print(f"Saving featurizer to {featurizer_path}...")
    featurizer.save(featurizer_path)
    
    print("\n Done! You can now run inference using:")
    print(f"python src/inference.py +inference.checkpoint_path=YOUR_CKPT +inference.scaler_path={scaler_path} ...")

if __name__ == "__main__":
    main()
