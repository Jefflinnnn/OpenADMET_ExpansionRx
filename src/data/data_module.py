import logging
from pathlib import Path
from typing import Optional, List, Tuple, Any, Union

import joblib
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
import torch_geometric.data
from torch_geometric.data import Batch
from sklearn.preprocessing import StandardScaler

# Assuming this exists in your project structure
try:
    from src.models.featurizer import MoleculeFeaturizer
except ImportError:
    class MoleculeFeaturizer:
        def featurize(self, smiles):
            raise NotImplementedError("MoleculeFeaturizer not found.")

# Configure logging
logger = logging.getLogger(__name__)

class MoleculeDataset(Dataset):
    """Dataset that converts DeepChem/Raw graphs to PyTorch Geometric format."""
    
    def __init__(self, graphs, targets=None, molecule_names=None, expected_feature_dim=None):
        self.graphs = graphs
        self.targets = targets
        self.molecule_names = molecule_names or [None] * len(graphs)
        self.expected_feature_dim = expected_feature_dim
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        graph = self.graphs[idx]
        mol_name = self.molecule_names[idx]
        
        try:
            # 1. Extract Node Features (x)
            if hasattr(graph, 'node_features'):
                x = torch.tensor(graph.node_features, dtype=torch.float)
            elif hasattr(graph, 'x'):
                x = graph.x
            else:
                x = torch.tensor(graph.get_node_features(), dtype=torch.float)
            
            # 2. Extract Edge Index
            if hasattr(graph, 'edge_index'):
                raw_edges = graph.edge_index
            else:
                raw_edges = graph.get_edge_index()
            
            edge_tensor = torch.tensor(raw_edges, dtype=torch.long)
            
            # Ensure shape is [2, Num_Edges]
            if edge_tensor.ndim == 2:
                if edge_tensor.shape[0] != 2 and edge_tensor.shape[1] == 2:
                    edge_index = edge_tensor.t().contiguous()
                else:
                    edge_index = edge_tensor.contiguous()
            else:
                 edge_index = edge_tensor

            # -------------------------------------------------------
            # 3. (NEW) Extract Edge Features (Crucial for Bond Chemistry)
            # -------------------------------------------------------
            edge_attr = None
            if hasattr(graph, 'edge_features') and graph.edge_features is not None:
                # DeepChem style
                edge_attr = torch.tensor(graph.edge_features, dtype=torch.float)
            elif hasattr(graph, 'edge_attr') and graph.edge_attr is not None:
                # PyG style
                edge_attr = graph.edge_attr
                
            # Extra Features (ECFP)
            ecfp = None
            if hasattr(graph, 'ecfp'):
                ecfp = torch.tensor(graph.ecfp, dtype=torch.float).unsqueeze(0) # [1, 2048]
            
            # Validation: Dimensions
            if x.dim() != 2 or x.shape[0] == 0:
                logger.warning(f"Skipping {mol_name}: Invalid dimensions {x.shape}")
                return None
                
            if self.expected_feature_dim is not None:
                if x.shape[1] != self.expected_feature_dim:
                    logger.warning(f"Skipping {mol_name}: Feature dim mismatch. Expected {self.expected_feature_dim}, got {x.shape[1]}")
                    return None
            
            # 4. Construct Data object (Including Edge Attributes!)
            data = torch_geometric.data.Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
            if ecfp is not None:
                data.extra_features = ecfp # Store as extra_features for the model to find
            
            # 5. Targets (y)
            if self.targets is not None:
                y = torch.tensor(self.targets[idx], dtype=torch.float)
                data.y = y.view(1, -1) 
            
            return data

        except Exception as e:
            logger.warning(f"Skipping {mol_name}: {str(e)}")
            return None

class MoleculeDataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_path: Path,
        val_path: Optional[Path] = None,
        test_path: Optional[Path] = None,
        featurizer: Optional[MoleculeFeaturizer] = None,
        batch_size: int = 32,
        num_workers: int = 0,
        target_columns: Optional[List[str]] = None,
        apply_transform: bool = True, # Renamed from apply_log_transform to be generic
        featurized_cache_dir: Optional[Path] = None,
        **kwargs # Swallow legacy args like log_epsilon
    ):
        super().__init__()
        self.train_path = Path(train_path)
        self.val_path = Path(val_path) if val_path else None
        self.test_path = Path(test_path) if test_path else None
        
        self.featurizer = featurizer
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.target_columns = target_columns
        self.apply_transform = apply_transform
        
        # Define Property Groups
        self.log_cols = [
            "KSOL", "HLM CLint", "MLM CLint", 
            "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux"
        ]
        self.logit_cols = ["MPPB", "MBPB", "MGMB"]
        self.identity_cols = ["LogD"] # Already log-scale

        # State & Caching
        self.featurized_cache_dir = Path(featurized_cache_dir) if featurized_cache_dir else None
        if self.featurized_cache_dir:
            self.featurized_cache_dir.mkdir(parents=True, exist_ok=True)

        self.scaler = StandardScaler()
        self._fitted = False
        self._node_feature_dim = None
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    @property
    def node_feature_dim(self) -> int:
        if self._node_feature_dim is None:
            raise ValueError("DataModule setup() has not been called yet.")
        return self._node_feature_dim

    def _transform_targets(self, values: np.ndarray, columns: List[str]) -> np.ndarray:
        """Applies domain-specific transforms (Log10, Logit, None)."""
        if not self.apply_transform:
            return values
        
        out = values.copy()
        
        for idx, col in enumerate(columns):
            # 1. Log10 Group (Solubility, Clearance, Permeability)
            if col in self.log_cols:
                # Add epsilon for stability
                out[:, idx] = np.log10(out[:, idx] + 1e-6)
                
            # 2. Logit Group (Protein Binding %)
            elif col in self.logit_cols:
                # Convert % to fraction [0, 1]
                val = out[:, idx] / 100.0
                # Clip to avoid Inf (0.1% to 99.9%)
                val = np.clip(val, 0.001, 0.999)
                # Logit transform: ln(p / (1-p))
                out[:, idx] = np.log(val / (1 - val))
            
            # LogD - Do nothing
            
        return out

    def _inverse_transform_targets(self, values: np.ndarray, columns: List[str]) -> np.ndarray:
        """Reverses domain-specific transforms."""
        if not self.apply_transform:
            return values
            
        out = values.copy()
        
        for idx, col in enumerate(columns):
            # 1. Inverse Log10
            if col in self.log_cols:
                out[:, idx] = np.power(10, out[:, idx]) - 1e-6
                # Ensure non-negative physical values
                out[:, idx] = np.maximum(out[:, idx], 0.0)

            # 2. Inverse Logit (Sigmoid -> %)
            elif col in self.logit_cols:
                # Sigmoid: 1 / (1 + e^-x)
                fraction = 1.0 / (1.0 + np.exp(-out[:, idx]))
                # Convert fraction back to %
                out[:, idx] = fraction * 100.0
        
        return out

    def _load_and_featurize(self, path: Path, split_name: str) -> Tuple[List[Any], pd.DataFrame, List[str]]:
        # 1. Cache Check
        cache_file = None
        if self.featurized_cache_dir:
            cache_file = self.featurized_cache_dir / f"{split_name}_data.pt"
            if cache_file.exists():
                logger.info(f"Loading {split_name} data from cache: {cache_file}")
                return torch.load(cache_file, weights_only=False)

        # 2. Load & Featurize
        logger.info(f"Processing {split_name} data from: {path}")
        df = pd.read_csv(path)
        
        if self.featurizer is None:
            self.featurizer = MoleculeFeaturizer(use_ecfp=True)
            
        smiles_list = df['SMILES'].tolist()
        raw_graphs = self.featurizer.featurize(smiles_list)
        
        mol_names = df['Molecule Name'].tolist() if 'Molecule Name' in df.columns else [str(i) for i in range(len(df))]

        # 3. Filter Invalid
        valid_indices = [i for i, g in enumerate(raw_graphs) if g is not None]
        graphs = [raw_graphs[i] for i in valid_indices]
        df = df.iloc[valid_indices].reset_index(drop=True)
        mol_names = [mol_names[i] for i in valid_indices]

        # 4. Filter Dimensions
        if self._node_feature_dim is not None:
            valid_dim_indices = []
            for i, g in enumerate(graphs):
                f_shape = g.x.shape[1] if hasattr(g, 'x') else g.node_features.shape[1]
                if f_shape == self._node_feature_dim:
                    valid_dim_indices.append(i)
            
            if len(valid_dim_indices) < len(graphs):
                logger.warning(f"Dropping {len(graphs) - len(valid_dim_indices)} graphs due to feature dimension mismatch.")
                graphs = [graphs[i] for i in valid_dim_indices]
                df = df.iloc[valid_dim_indices].reset_index(drop=True)
                mol_names = [mol_names[i] for i in valid_dim_indices]

        if not graphs:
            raise ValueError(f"No valid molecules found in {split_name} split!")

        result = (graphs, df, mol_names)

        if cache_file:
            logger.info(f"Saving {split_name} data to cache: {cache_file}")
            torch.save(result, cache_file)
        
        return result

    def setup(self, stage: Optional[str] = None):
        # ----------------------------------------
        # 1. Process Training Data
        # ----------------------------------------
        train_graphs, train_df, train_names = self._load_and_featurize(self.train_path, "train")
        
        # Detect Dimensions
        sample_graph = train_graphs[0]
        if hasattr(sample_graph, 'x') and sample_graph.x is not None:
             self._node_feature_dim = sample_graph.x.shape[1]
        elif hasattr(sample_graph, 'node_features'):
             self._node_feature_dim = sample_graph.node_features.shape[1]
        
        # Edge Detection for debugging
        edge_dim = 0
        if hasattr(sample_graph, 'edge_attr') and sample_graph.edge_attr is not None:
            edge_dim = sample_graph.edge_attr.shape[1]
        elif hasattr(sample_graph, 'edge_features') and sample_graph.edge_features is not None:
             edge_dim = sample_graph.edge_features.shape[1]
        
        logger.info(f"Dimensions detected - Nodes: {self._node_feature_dim}, Edges: {edge_dim}")

        if self.target_columns is None:
            self.target_columns = [c for c in train_df.columns if c not in ['SMILES', 'Molecule Name', 'id']]

        # Prepare Targets (New Logic)
        train_targets_raw = train_df[self.target_columns].values.astype(np.float32)
        # 1. Domain Transform
        train_targets_transformed = self._transform_targets(train_targets_raw, self.target_columns)
        
        # 2. Standard Scaling (Z-Score) on top of transformed data
        # FIX: Calculate mean/std ignoring NaNs so we don't underestimate variance of sparse tasks
        # train_targets_transformed might have NaNs
        means = np.nanmean(train_targets_transformed, axis=0)
        stds = np.nanstd(train_targets_transformed, axis=0)

        # Handle constant columns (std=0) to avoid div/0
        stds = np.where(stds == 0, 1.0, stds)

        self.scaler.mean_ = means
        self.scaler.scale_ = stds
        self.scaler.var_ = stds ** 2
        self.scaler.n_samples_seen_ = np.sum(~np.isnan(train_targets_transformed), axis=0)
        self._fitted = True
        
        train_targets_final = self.scaler.transform(train_targets_transformed)

        self.train_dataset = MoleculeDataset(
            train_graphs, train_targets_final, train_names, expected_feature_dim=self._node_feature_dim
        )

        # ----------------------------------------
        # 2. Process Validation Data
        # ----------------------------------------
        if self.val_path:
            val_graphs, val_df, val_names = self._load_and_featurize(self.val_path, "val")
            val_targets_raw = val_df[self.target_columns].values.astype(np.float32)
            val_targets_transformed = self._transform_targets(val_targets_raw, self.target_columns)
            val_targets_final = self.scaler.transform(val_targets_transformed)
            
            self.val_dataset = MoleculeDataset(
                val_graphs, val_targets_final, val_names, expected_feature_dim=self._node_feature_dim
            )

        # ----------------------------------------
        # 3. Process Test Data
        # ----------------------------------------
        if self.test_path:
            test_graphs, test_df, test_names = self._load_and_featurize(self.test_path, "test")
            
            has_targets = all(col in test_df.columns for col in self.target_columns)
            test_targets_final = None
            
            if has_targets:
                test_targets_raw = test_df[self.target_columns].values.astype(np.float32)
                test_targets_transformed = self._transform_targets(test_targets_raw, self.target_columns)
                test_targets_final = self.scaler.transform(test_targets_transformed)
            
            self.test_dataset = MoleculeDataset(
                test_graphs, test_targets_final, test_names, expected_feature_dim=self._node_feature_dim
            )

    def inverse_transform_predictions(self, predictions: np.ndarray) -> np.ndarray:
        """Inverse transforms: Scaler -> Domain Transform -> Original Units"""
        if not self._fitted:
            raise RuntimeError("Scaler not fitted. Call setup() first.")
        
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
            
        # 1. Reverse Standard Scaler
        unscaled = self.scaler.inverse_transform(predictions)
        
        # 2. Reverse Domain Transform
        return self._inverse_transform_targets(unscaled, self.target_columns)

    @staticmethod
    def _collate_graphs(batch):
        batch = [item for item in batch if item is not None]
        if not batch: return None
        return Batch.from_data_list(batch)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, 
                          num_workers=self.num_workers, collate_fn=self._collate_graphs)

    def val_dataloader(self):
        if not self.val_dataset: return None
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, 
                          num_workers=self.num_workers, collate_fn=self._collate_graphs)

    def test_dataloader(self):
        if not self.test_dataset: return None
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, 
                          num_workers=self.num_workers, collate_fn=self._collate_graphs)

    def save_state(self, path: Path):
        """Saves scaler state and configs."""
        state = {
            'scaler': self.scaler,
            'target_columns': self.target_columns,
            'log_cols': self.log_cols,
            'logit_cols': self.logit_cols,
            'apply_transform': self.apply_transform,
            'feature_dim': self._node_feature_dim
        }
        joblib.dump(state, path)
    
    def load_state(self, path: Path):
        """Loads scaler state and configs."""
        state = joblib.load(path)
        self.scaler = state['scaler']
        self.target_columns = state.get('target_columns')
        self.log_cols = state.get('log_cols', [])
        self.logit_cols = state.get('logit_cols', [])
        self.apply_transform = state.get('apply_transform', True)
        self._node_feature_dim = state.get('feature_dim')
        self._fitted = True