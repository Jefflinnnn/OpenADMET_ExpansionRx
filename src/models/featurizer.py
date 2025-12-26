import deepchem as dc
from typing import List, Optional
import pickle
from pathlib import Path

class MoleculeFeaturizer:
    """Wrapper around DeepChem featurizers for molecule graph features."""
    
    def __init__(self, featurizer_type: str = "molgraph", use_edges: bool = True):
        self.featurizer_type = featurizer_type
        self.use_edges = use_edges
        self._featurizer = self._build_featurizer()
    
    def _build_featurizer(self):
        if self.featurizer_type == "molgraph":
            return dc.feat.MolGraphConvFeaturizer(use_edges=self.use_edges)
        # Add other featurizer types as needed
        else:
            raise ValueError(f"Unknown featurizer type: {self.featurizer_type}")
    
    def featurize(self, smiles_list: List[str]) -> List:
        """Featurize a list of SMILES strings."""
        return self._featurizer.featurize(smiles_list)
    
    def save(self, path: Path):
        """Save featurizer config for reproducibility."""
        with open(path, 'wb') as f:
            pickle.dump({'type': self.featurizer_type, 'use_edges': self.use_edges}, f)
    
    @classmethod
    def load(cls, path: Path):
        """Load featurizer from saved config."""
        with open(path, 'rb') as f:
            config = pickle.load(f)
        return cls(**config)