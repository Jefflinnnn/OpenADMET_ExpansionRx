from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field 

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
    #TODO: Add scaffold data config

@dataclass
class CvData(Data):
    method: str = "cv"
    #TODO: Add cv data config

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
    raw_dir: str = "${paths.data_dir}/01_raw"
    splits_dir: str = "${paths.data_dir}/02_splits/${data.method}"
    training_dir: str = "${paths.splits_dir}/training"
    validation_dir: str = "${paths.splits_dir}/validation"
    blind_test_dir: str = "${paths.splits_dir}/testing"