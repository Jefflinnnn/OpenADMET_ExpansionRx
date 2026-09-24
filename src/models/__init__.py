from typing import Type
from src.models.base import BaseMoleculeModel 

_MODEL_REGISTRY = {}

def register_model(name: str):
    """Decorator to register models"""
    def decorator(model_class: Type[BaseMoleculeModel]):
        _MODEL_REGISTRY[name] = model_class
        return model_class
    return decorator

def get_model(model_name: str) -> Type[BaseMoleculeModel]:
    """Get model class by name"""
    if model_name not in _MODEL_REGISTRY:
        # Sort keys for cleaner error message
        available = sorted(list(_MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")
    
    return _MODEL_REGISTRY[model_name]

# ==========================================
# REGISTER MODELS
# ==========================================

# 1. Standard Multi-Task MPNN (Baseline)
from src.models.mpnn import MultiTaskMoleculeModel
register_model("gcn")(MultiTaskMoleculeModel)

# 2. Grouped Multi-Head MPNN (New Architecture)
from src.models.grouped_mpnn import GroupedMPNN
register_model("grouped_mpnn")(GroupedMPNN)

# 3. Grouped Multi-Head Attention MPNN
from src.models.grouped_gat import GroupedAttentionMPNN
register_model("grouped_gat")(GroupedAttentionMPNN)

# 4. Grouped Multi-Head Attention MPNN V2
from src.models.grouped_gat_v2 import GroupedAttentionMPNNV2
register_model("grouped_gat_v2")(GroupedAttentionMPNNV2)

# 5. Grouped GINE (With Edge Features & ECFP)
from src.models.gin import GroupedGIN
register_model("gin")(GroupedGIN)

# 6. Grouped GINE v2 (Enhanced Architecture)
from src.models.gin_v2 import GroupedGINv2
register_model("gin_v2")(GroupedGINv2)

# 7. D-MPNN (Directed Message Passing Neural Network - Chemprop-style)
from src.models.dmpnn import DMPNN
register_model("dmpnn")(DMPNN)