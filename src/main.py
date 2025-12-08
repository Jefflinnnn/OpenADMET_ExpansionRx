import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base = None, config_path = "../conf", config_name = "config")
def my_hydra_app(cfg: DictConfig) -> None:
    return  


if __name__ == "__main__":
    pass 