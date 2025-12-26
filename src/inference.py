import hydra
from omegaconf import DictConfig
import torch
import pandas as pd
from pathlib import Path
import numpy as np

from src.models import get_model
from src.models.featurizer import MoleculeFeaturizer
from src.data.data_module import MoleculeDataModule

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Load featurizer and scaler
    featurizer = MoleculeFeaturizer.load(Path(cfg.inference.featurizer_path))
    data_module = MoleculeDataModule(
        test_path=Path(cfg.inference.test_path),
        featurizer=featurizer,
    )
    data_module.load_scaler(Path(cfg.inference.scaler_path))
    data_module.setup()
    
    # Get model class and load model
    ModelClass = get_model(cfg.inference.model_architecture)
    model = ModelClass.load_from_checkpoint(cfg.inference.checkpoint_path)
    model.eval()
    
    # Predict
    predictions = []
    with torch.no_grad():
        for batch in data_module.test_dataloader():
            preds = model(batch)
            predictions.append(preds.cpu().numpy())
    
    predictions = np.concatenate(predictions, axis=0)
    
    # Inverse transform
    predictions_unscaled = data_module.inverse_transform(predictions)
    
    # Save
    output_df = pd.DataFrame(predictions_unscaled, columns=cfg.training.target_columns)
    output_df.to_csv(Path(cfg.inference.output_path), index=False)

if __name__ == "__main__":
    main()