"""
Molecule Featurizer with enhanced fingerprint support.

Supports:
- DeepChem MolGraphConvFeaturizer for graph features
- Standard ECFP (radius 2)
- Multi-scale ECFP (radius 2, 4, 6) for broader structural patterns
"""

import deepchem as dc
from typing import List, Optional
import pickle
from pathlib import Path
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class MoleculeFeaturizer:
    """Wrapper around DeepChem featurizers for molecule graph features."""
    
    def __init__(
        self, 
        featurizer_type: str = "molgraph", 
        use_edges: bool = True, 
        use_ecfp: bool = False,
        ecfp_mode: str = "standard",  # "standard" or "multiscale"
        ecfp_bits: int = 1024
    ):
        """
        Initialize the molecule featurizer.
        
        Args:
            featurizer_type: Type of graph featurizer ("molgraph")
            use_edges: Whether to include edge/bond features
            use_ecfp: Whether to compute ECFP fingerprints
            ecfp_mode: "standard" (radius=2) or "multiscale" (radius=2,4,6)
            ecfp_bits: Number of bits per fingerprint (total will be 3x for multiscale)
        """
        self.featurizer_type = featurizer_type
        self.use_edges = use_edges
        self.use_ecfp = use_ecfp
        self.ecfp_mode = ecfp_mode
        self.ecfp_bits = ecfp_bits
        
        self._featurizer = self._build_featurizer()
        
        # ECFP is now computed directly via RDKit MorganGenerator (no DeepChem)
        # This avoids the deprecation warning from DeepChem's CircularFingerprint
    
    def _build_featurizer(self):
        if self.featurizer_type == "molgraph":
            return dc.feat.MolGraphConvFeaturizer(use_edges=self.use_edges)
        else:
            raise ValueError(f"Unknown featurizer type: {self.featurizer_type}")
    
    def _compute_standard_ecfp(self, smiles: str) -> Optional[np.ndarray]:
        """
        Compute standard ECFP fingerprint (radius 2) using modern RDKit API.
        
        Returns:
            Fingerprint array of shape [ecfp_bits]
        """
        if not RDKIT_AVAILABLE:
            raise ImportError("RDKit is required for ECFP")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        try:
            from rdkit.Chem import rdFingerprintGenerator
            
            # Create Morgan generator (ECFP with radius 2)
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=self.ecfp_bits)
            fp = gen.GetFingerprint(mol)
            
            return np.array(fp, dtype=np.float32)
            
        except Exception:
            return None
    
    def _compute_multiscale_ecfp(self, smiles: str) -> Optional[np.ndarray]:
        """
        Compute multi-scale ECFP fingerprints (radius 2, 4, 6).
        
        This captures structural patterns at multiple scales:
        - Radius 2: Local atom environments (~2-3 bonds)
        - Radius 4: Medium-range patterns (~4-5 bonds)
        - Radius 6: Extended pharmacophores (~6-7 bonds)
        
        Returns:
            Concatenated fingerprint array of shape [3 * ecfp_bits]
        """
        if not RDKIT_AVAILABLE:
            raise ImportError("RDKit is required for multiscale ECFP")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        try:
            from rdkit.Chem import rdFingerprintGenerator
            
            # Compute fingerprints at multiple radii using MorganGenerator (modern API)
            bits_per_scale = self.ecfp_bits // 3  # Divide bits across scales
            
            # Create generators for each radius
            gen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits_per_scale)
            gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=4, fpSize=bits_per_scale)
            gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=6, fpSize=bits_per_scale)
            
            # Generate fingerprints
            fp2 = gen2.GetFingerprint(mol)
            fp4 = gen4.GetFingerprint(mol)
            fp6 = gen6.GetFingerprint(mol)
            
            # Convert to numpy arrays and concatenate
            arr2 = np.array(fp2, dtype=np.float32)
            arr4 = np.array(fp4, dtype=np.float32)
            arr6 = np.array(fp6, dtype=np.float32)
            
            return np.concatenate([arr2, arr4, arr6])
            
        except Exception:
            return None
    
    def featurize(self, smiles_list: List[str]) -> List:
        """Featurize a list of SMILES strings."""
        graphs = self._featurizer.featurize(smiles_list)
        
        if self.use_ecfp:
            # Use RDKit MorganGenerator directly (no DeepChem)
            for i, (graph, smiles) in enumerate(zip(graphs, smiles_list)):
                if hasattr(graph, 'node_features'):
                    if self.ecfp_mode == "multiscale":
                        ecfp = self._compute_multiscale_ecfp(smiles)
                    else:
                        ecfp = self._compute_standard_ecfp(smiles)
                    
                    if ecfp is not None:
                        graph.ecfp = ecfp
        
        return graphs
    
    @property
    def ecfp_dim(self) -> int:
        """Return the dimension of ECFP fingerprint."""
        if not self.use_ecfp:
            return 0
        if self.ecfp_mode == "multiscale":
            return (self.ecfp_bits // 3) * 3  # Rounded to be divisible by 3
        return self.ecfp_bits
    
    def save(self, path: Path):
        """Save featurizer config for reproducibility."""
        config = {
            'type': self.featurizer_type, 
            'use_edges': self.use_edges,
            'use_ecfp': self.use_ecfp,
            'ecfp_mode': self.ecfp_mode,
            'ecfp_bits': self.ecfp_bits
        }
        with open(path, 'wb') as f:
            pickle.dump(config, f)
    
    @classmethod
    def load(cls, path: Path) -> 'MoleculeFeaturizer':
        """Load featurizer from saved config."""
        with open(path, 'rb') as f:
            config = pickle.load(f)
        
        return cls(
            featurizer_type=config.get('type', 'molgraph'),
            use_edges=config.get('use_edges', True),
            use_ecfp=config.get('use_ecfp', False),
            ecfp_mode=config.get('ecfp_mode', 'standard'),
            ecfp_bits=config.get('ecfp_bits', 1024)
        )