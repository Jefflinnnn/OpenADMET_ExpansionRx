import hydra
from omegaconf import DictConfig
import torch
import pandas as pd
from pathlib import Path
import numpy as np
from typing import List

from src.models import get_model
from src.models.featurizer import MoleculeFeaturizer
from src.data.data_module import MoleculeDataModule

def ensemble_predict(
    model_paths: List[Path],
    model_architecture: str,
    data_module: MoleculeDataModule,
    aggregation: str = "mean"
) -> np.ndarray:
    """Average predictions from multiple models."""
    all_predictions = []
    ModelClass = get_model(model_architecture)
    
    for model_path in model_paths:
        model = ModelClass.load_from_checkpoint(str(model_path))
        model.eval()
        
        predictions = []
        with torch.no_grad():
            for batch in data_module.test_dataloader():
                preds = model(batch)
                predictions.append(preds.cpu().numpy())
        
        all_predictions.append(np.concatenate(predictions, axis=0))
    
    # Stack: shape (n_models, n_samples, n_tasks)
    stacked = np.stack(all_predictions, axis=0)
    
    if aggregation == "mean":
        return np.mean(stacked, axis=0)
    elif aggregation == "median":
        return np.median(stacked, axis=0)
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Load featurizer and scaler (same for all models)
    featurizer = MoleculeFeaturizer.load(Path(cfg.ensemble.featurizer_path))
    data_module = MoleculeDataModule(
        test_path=Path(cfg.ensemble.test_path),
        featurizer=featurizer,
    )
    data_module.load_scaler(Path(cfg.ensemble.scaler_path))
    data_module.setup()
    
    # Load all model checkpoints
    checkpoint_dir = Path(cfg.ensemble.checkpoint_dir)
    model_paths = sorted(checkpoint_dir.glob("*.ckpt"))[:5]  # Top 5 models
    
    # Ensemble prediction
    predictions = ensemble_predict(
        model_paths, 
        cfg.ensemble.model_architecture,
        data_module, 
        aggregation=cfg.ensemble.aggregation
    )
    
    # Inverse transform
    predictions_unscaled = data_module.inverse_transform(predictions)
    
    # Save
    output_df = pd.DataFrame(predictions_unscaled, columns=cfg.training.target_columns)
    output_df.to_csv(Path(cfg.ensemble.output_path), index=False)

if __name__ == "__main__":
    main()