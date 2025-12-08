from pathlib import Path
from omegaconf import DictConfig, OmegaConf
import logging

log = logging.getLogger(__name__)

def ensure_dir_structure(cfg: DictConfig) -> None:
    """
    Iterates through the 'paths' config section and creates folders.
    """
    # We convert the 'paths' section of the config to a standard dict
    if "paths" not in cfg:
        log.warning("No 'paths' section found in config. Skipping directory creation.")
        return

    for key, path_str in cfg.paths.items():
        # Skip the root definitions, we only want the leaf folders
        if key in ["root_dir", "data_dir"]: 
            continue
            
        path = Path(path_str)
        if not path.exists():
            log.info(f"Creating directory: {path}")
            path.mkdir(parents=True, exist_ok=True)