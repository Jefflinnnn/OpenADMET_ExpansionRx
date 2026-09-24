import hydra
from omegaconf import DictConfig, ListConfig
import torch
import pandas as pd
from pathlib import Path
import numpy as np
import omegaconf
import typing
import sys

# Enable loading of robust checkpoints (PyTorch 2.6+ requires explicit safe globals)
torch.serialization.add_safe_globals([
    DictConfig, 
    ListConfig, 
    omegaconf.base.ContainerMetadata, 
    typing.List,
    int,
    set,
    frozenset,
])

from src.models import get_model
from src.models.featurizer import MoleculeFeaturizer
from src.data.data_module import MoleculeDataModule, MoleculeDataset

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    # Required paths (passed via command line overrides)
    # python src/inference.py +checkpoint_path=... +scaler_path=... +featurizer_path=... +data=full
    
    # 1. Resolve Paths
    # We allow the user to override these, or we infer from a "run_dir" if provided
    # For now, assume explicit paths or use 'latest' logic if implemented.
    
    if not hasattr(cfg, 'inference'):
        # Fallback if config doesn't have inference block
        print("Error: Config missing 'inference' block or arguments.") 
        print("Usage: python src/inference.py +checkpoint_path=path/to/ckpt +scaler_path=path/to/scaler.pkl +featurizer_path=path/to/featurizer.pkl smiles='C1=CC=C...'" )
        return

    print(f"Loading resources...")
    print(f"  Checkpoint: {cfg.inference.checkpoint_path}")
    print(f"  Scaler:     {cfg.inference.scaler_path}")
    
    # 2. Load Artifacts
    if hasattr(cfg.inference, 'featurizer_path'):
         featurizer = MoleculeFeaturizer.load(Path(cfg.inference.featurizer_path))
    else:
         # Fallback default
         featurizer = MoleculeFeaturizer(use_ecfp=True)
    
    # 3. Setup Data Source
    smiles_input = getattr(cfg.inference, 'smiles', None)
    csv_input = getattr(cfg.inference, 'csv_path', None)
    
    if smiles_input:
        print(f"\nProcessing Single SMILES: {smiles_input}")
        # Create a dummy dataframe
        df = pd.DataFrame({'SMILES': [smiles_input], 'Molecule Name': ['Input_Mol']})
        # Create a temporary csv to reuse DataModule logic exactly (safest for reproducibility)
        temp_path = Path("temp_inference.csv")
        df.to_csv(temp_path, index=False)
        data_path = temp_path
    elif csv_input:
        print(f"\nProcessing CSV: {csv_input}")
        data_path = Path(csv_input)
    else:
        print("Error: No input provided. Set +inference.smiles='...' or +inference.csv_path='...'")
        return

    # 4. Initialize DataModule (Test Mode)
    # We use the loaded scaler to ensure we can inverse transform correctly
    data_module = MoleculeDataModule(
        train_path=data_path, # Dummy, unused
        test_path=data_path,  # This is what we read
        featurizer=featurizer,
        batch_size=1,
        target_columns=cfg.training.target_columns
    )
    
    # Load the scaler state!
    data_module.load_state(Path(cfg.inference.scaler_path))
    
    # Manually setup the test dataset
    # (We call internal method to avoid full setup() requiring train files)
    test_graphs, test_df, test_names = data_module._load_and_featurize(data_path, "test")
    
    # Create dataset without targets (we are predicting)
    # Note: MoleculeDataset expects targets, we can pass zeros if unknown
    dummy_targets = np.zeros((len(test_graphs), len(cfg.training.target_columns)))
    
    data_module.test_dataset = MoleculeDataset( # Access inner class if defined outside or imported
        # Actually it's imported in data_module.py on top level usually? 
        # Let's check imports. It is 'MoleculeDataset'.
        graphs=test_graphs,
        targets=None, # Predictions don't need targets in Dataset usually, but our code might expect it?
                      # Looking at MoleculeDataset: "if self.targets is not None: ... else: (no y)"
                      # So passing None is fine!
        molecule_names=test_names,
        expected_feature_dim=data_module._node_feature_dim 
    )
    
    # 5. Load Model
    # Architecture might need to be inferred or passed
    arch = getattr(cfg.inference, 'architecture', cfg.model.architecture)
    ModelClass = get_model(arch)
    
    print(f"Loading model architecture: {arch}")
    model = ModelClass.load_from_checkpoint(
        cfg.inference.checkpoint_path, 
        map_location=torch.device('cpu'), # Inference on CPU is safe default
        weights_only=False
    )
    model.eval()
    
    # 6. Predict
    print("Running Inference...")
    predictions = []
    
    # Simple Loop
    loader = data_module.test_dataloader()
    with torch.no_grad():
        for batch in loader:
            preds = model(batch)
            predictions.append(preds)
            
    all_preds = torch.cat(predictions, dim=0)
    
    # 7. Inverse Transform
    final_preds = data_module.inverse_transform_predictions(all_preds)
    
    # 8. Output
    target_cols = data_module.target_columns
    
    if smiles_input:
        print("\n" + "="*50)
        print(f"Prediction Results for: {smiles_input}")
        print("="*50)
        # Print dictionary style
        for i, col in enumerate(target_cols):
            val = final_preds[0][i]
            print(f"{col:<35}: {val:.4f}")
        print("="*50 + "\n")
        
        # Cleanup
        if Path("temp_inference.csv").exists():
            Path("temp_inference.csv").unlink()
       
    else:
        # Save CSV
        out_path = getattr(cfg.inference, 'output_path', 'predictions.csv')
        df_out = pd.DataFrame(final_preds, columns=target_cols)
        
        # Match train.csv header order: Molecule Name, SMILES, Targets...
        df_out.insert(0, "Molecule Name", test_names)
        
        if 'SMILES' in test_df.columns:
            df_out.insert(1, "SMILES", test_df['SMILES'])
            
        df_out.to_csv(out_path, index=False)
        print(f"Predictions saved to {out_path}")

if __name__ == "__main__":
    main()