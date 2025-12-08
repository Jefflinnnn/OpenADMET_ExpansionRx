import pandas as pd 
import hydra
from omegaconf import OmegaConf
from omegaconf import DictConfig

import logging
from pathlib import Path

from src.utils.io_utils import ensure_dir_structure


# Configure Logging
logging.basicConfig(level=logging.INFO, 
                    format = "%(asctime)s - %(levelname)s - %(message)s",
                    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def get_project_root() -> Path: 
    """
    Gets the parent path
    """
    return Path(__file__).resolve().parents[2]

def fetch_hf_raws(cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]: 
    """
    Fetches data from hugging face. 
    Requires huggingface-cli login in the command line.
    """
    logger.info("Downloading data from Hugging Face...")
    
    train_df = pd.read_csv(cfg.urls.training)
    blinded_test_df = pd.read_csv(cfg.urls.blinded_test)
        
    logger.info(f"Data fetched")
    return (train_df, blinded_test_df)

def random_split(df: pd.DataFrame, cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    pass 

def scaffold_split():
    pass 

def cv_split():
    pass  
    
def temporal_split(df: pd.DataFrame, cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Orders based on ID then splits the dataset based on the split percentage
    """
    # Just in case 
    df_ids_sorted = df.sort_values(by = cfg.data.id_column).reset_index(drop = True)
    
    # Because IDs are ordered:
    total_molecules_count = len(df_ids_sorted)
    idx_split = int(total_molecules_count * cfg.data.split_ratio)
    
    # Split into train and validation
    train, validation = df_ids_sorted[:idx_split], df_ids_sorted[idx_split:]
    
    logger.info(f"Split Data - Train: {len(train)}, Validation: {len(validation)}")
    return (train, validation)

# (Not needed, but for Practice?)
def get_data(url, local_path):
    local_path = Path(local_path)
    
    # Load from disk
    if local_path.exists():
        logger.info(f"Found local cache at {local_path}. Loading...")
        return pd.read_csv(local_path)
    
    # Download and Save
    logger.info(f"Local cache missing. Downloading from {url}...")
    df = pd.read_csv(url)
    
    # Ensure directory exists (just in case)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(local_path, index=False)
    logger.info(f"Saved cache to {local_path}")
    return df

def apply_split_strategy(df: pd.DataFrame, cfg: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Routes the dataframe to the correct splitting function based on config.
    """
    method = cfg.data.method
    
    if method == "temporal":
        return temporal_split(df, cfg)
    elif method == "random":
        raise NotImplementedError("random split not ready.")
    elif method == "scaffold":
        raise NotImplementedError("Scaffold split not ready.")
    elif method == "cv":
        raise NotImplementedError("Cross-validation split not ready.")
    else:
        raise ValueError(f"Unknown split method: {method}")

def save_data(train_df, val_df, cfg):
    train_df.to_csv(Path(cfg.paths.training)/'train.csv', index = False)
    val_df.to_csv(Path(cfg.paths.validation)/'validation.csv', index = False)
    logging.info(f"Split data saved to: {cfg.paths.splits}")
    

@hydra.main(version_base = None, config_path = "../../conf", config_name = "config")
def main(cfg: DictConfig):
    # Seeing yaml config structure in terminal
    print(OmegaConf.to_yaml(cfg))
    
    # Creates folders if missing 
    ensure_dir_structure(cfg)
    
    # Load and split
    full_train = get_data(cfg.data.urls.training, Path(cfg.paths.training)/'train.csv')
    _ = get_data(cfg.data.urls.blinded_test, Path(cfg.paths.blind_test)/'test.csv')
    
    split_train, validation = apply_split_strategy(full_train, cfg)
    
    # Save
    save_data(split_train, validation, cfg)
    
    
if __name__ == "__main__":
    main()