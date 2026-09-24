from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field
from typing import Optional, List

### Data Config ###
@dataclass
class DataUrls: 
    training: str = "hf://datasets/openadmet/openadmet-expansionrx-challenge-train-data/expansion_data_train.csv"
    blinded_test: str = "hf://datasets/openadmet/openadmet-expansionrx-challenge-test-data-blinded/expansion_data_test_blinded.csv"
    
@dataclass 
class Data: 
    method: str = ""
    urls: DataUrls = field(default_factory=DataUrls)

@dataclass
class TemporalData(Data):
    method: str = "temporal"
    id_column: str = "Molecule Name"
    split_ratio: float = 0.80

@dataclass
class RandomData(Data):
    method: str = "random"
    split_ratio: float = 0.80
    shuffle: bool = True
    stratify: bool = False
    seed: int = 42

@dataclass
class ScaffoldData(Data):
    method: str = "scaffold"

@dataclass
class CvData(Data):
    method: str = "cv"

def register_data_configs():
    cs = ConfigStore.instance()
    cs.store(name="scaffold", group="data", node=ScaffoldData)
    cs.store(name="random", group="data", node=RandomData)
    cs.store(name="temporal", group="data", node=TemporalData)
    cs.store(name="cv", group="data", node=CvData)

### Paths Config ###
@dataclass
class DefaultPaths:
    root_dir: str = "${oc.env:PROJECT_ROOT, .}"
    data_dir: str = "${paths.root_dir}/data"
    raw: str = "${paths.data_dir}/01_raw" 
    splits: str = "${paths.data_dir}/02_splits/${data.method}"  
    training: str = "${paths.splits}/training"  
    validation: Optional[str] = "${paths.splits}/validation" 
    blind_test: str = "${paths.splits}/testing" 
    featurized_cache: str = "${paths.data_dir}/03_featurized/${data.method}"
    checkpoints: str = "${paths.root_dir}/checkpoints/${now:%Y-%m-%d}/${now:%H-%M-%S}"
    artifacts: str = "${paths.root_dir}/artifacts/${now:%Y-%m-%d}/${now:%H-%M-%S}"
    wandb_dir: str = "${paths.root_dir}/wandb"

### Model Config ###
@dataclass
class ModelConfig:
    architecture: str = "grouped_gat" 
    params: dict = field(default_factory=dict) 

@dataclass
class WandbConfig:
    project: str = "adme-multitask"
    run_name: str = "${now:%Y-%m-%d_%H-%M-%S}"
    entity: Optional[str] = "jefflinnnn-personal"

@dataclass
class TrainingConfig:
    # UPDATED: Stability settings by default
    batch_size: int = 64        # Increased for stability
    max_epochs: int = 300       # Allow long training
    min_epochs: int = 25        # Warmup
    lr: float = 0.0001          # Lower LR for smooth convergence
    
    loss_type: str = "huber"    # Robust loss
    accelerator: str = "mps"
    devices: int = 1
    log_every_n_steps: int = 10
    
    # Early Stopping
    save_top_k: int = 3
    early_stopping_patience: int = 50 # Increased patience for "jumpy" loss
    early_stopping_min_delta: float = 0.0001
    
    # NEW: Gradient Stability Params (Pass these to Trainer in train.py!)
    gradient_clip_val: float = 1.0 
    accumulate_grad_batches: int = 1

    target_columns: List[str] = field(default_factory=lambda: [
        "LogD", "KSOL", "HLM CLint", "MLM CLint", 
        "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux",
        "MPPB", "MBPB", "MGMB"
    ])
    # REMOVED: log_exclude_columns (We hardcoded this logic in DataModule)

@dataclass
class FeaturizerConfig:
    type: str = "molgraph"
    use_edges: bool = True  # Crucial for GATv2/GINE
    use_ecfp: bool = False  # Set to True for models expecting ECFP fusion (e.g., GIN with extra_feature_dim)
    ecfp_mode: str = "standard"  # "standard" or "multiscale"
    ecfp_bits: int = 1024  # Should match model.params.extra_feature_dim

def register_all_configs():
    """Register all configs with Hydra"""
    cs = ConfigStore.instance()
    
    # Register data configs
    register_data_configs()
    
    # Register model configs
    cs.store(name="grouped_gat", group="model", node=ModelConfig)
    cs.store(name="gcn", group="model", node=ModelConfig)
    
    # Register default groups
    cs.store(name="base_wandb", group="wandb", node=WandbConfig)
    cs.store(name="base_training", group="training", node=TrainingConfig)
    cs.store(name="base_featurizer", group="featurizer", node=FeaturizerConfig)
    
    # Store the default config composition
    cs.store(
        name="config",
        node=dict(
            # CRITICAL FIX: Added default data config to prevent path interpolation errors
            data=TemporalData(), 
            model=ModelConfig(),
            wandb=WandbConfig(),
            training=TrainingConfig(),
            featurizer=FeaturizerConfig(),
            paths=DefaultPaths()
        )
    )

# Register configs when module is imported
register_all_configs()