# OpenADMET + ExpansionRx Challenge

Multi-task graph neural network pipeline for predicting 9 ADMET endpoints from SMILES, built for the OpenADMET + ExpansionRx challenge.

## Task

Given a molecule's SMILES string, predict 9 ADMET assay endpoints:

- `LogD`
- `KSOL`
- `HLM CLint`
- `MLM CLint`
- `Caco-2 Permeability Papp A>B`
- `Caco-2 Permeability Efflux`
- `MPPB`
- `MBPB`
- `MGMB`

Scoring is per-endpoint MAE. Labels are sparse (not every molecule has every assay measured), and the challenge is explicitly **prospective**: molecule names are sorted temporally by order of synthesis, so a naive random split leaks future chemistry into training and overstates performance.

Training/blinded-test data is pulled directly from the `openadmet/openadmet-expansionrx-challenge-*` datasets on Hugging Face (see `conf/data/*.yaml`).

## Approach

### Data handling
- **Split strategy**: the primary split (`conf/data/temporal.yaml`) takes the first 80% of molecules (by synthesis order) as train and the last 20% as validation, to mimic the prospective nature of the real test set. `random.yaml` and `scaffold.yaml`/`cv.yaml` splits also exist as scaffolding for comparison, and `full.yaml` trains on all available data (used for the final production model, validated against the held-out temporal test set).
- **Target transforms**: most endpoints are log-transformed (only `LogD` is already log-scale); targets are then z-score normalized. A bug was found and fixed (`a62d28b`) where the scaler's mean/std were computed after mean-imputing NaNs, which underestimated variance for sparse tasks — fixed to compute `nanmean`/`nanstd` directly from the unimputed transformed targets.
- **Loss**: masked per-task loss (NaN-aware) averaged over tasks with available labels, configurable as Huber (default), MSE, or MAE (`src/models/base.py`).
- **Featurization**: DeepChem `MolGraphConvFeaturizer` for graph node/edge features, plus optional ECFP fingerprints (radius 2, or multiscale radius 2/4/6) concatenated as extra molecule-level features (`src/models/featurizer.py`).

### Model architectures explored
All models are multi-task GNN regressors sharing the same base class (`BaseMoleculeModel`) and data pipeline, registered in `src/models/__init__.py`:

| Architecture | File | Notes |
|---|---|---|
| `gcn` | `mpnn.py` | Baseline: plain GCN + global mean pool (first model, from `02_mpnn_exploration.py` notebook) |
| `grouped_mpnn` | `grouped_mpnn.py` | Multi-head MPNN with grouped task heads |
| `grouped_gat` | `grouped_gat.py` | Grouped multi-head graph attention MPNN |
| `grouped_gat_v2` | `grouped_gat_v2.py` | v2 of the above with extra pooling heads per layer |
| `gin` | `gin.py` | Grouped GINE with edge features + ECFP fingerprints |
| `gin_v2` | `gin_v2.py` | Enhanced GINE: virtual node, edge updates, attention-based pooling, LR warmup |
| `dmpnn` | `dmpnn.py` | Chemprop-style Directed MPNN |

Exploration progressed roughly baseline GCN → grouped/attention-based MPNNs → GINE variants → D-MPNN, adding ECFP features and architectural refinements (virtual nodes, edge updates, attention pooling) along the way. An ensemble trainer (`src/ensemble_train.py`) trains N seeded copies of a given architecture for later averaging (`src/ensemble_inference.py`).

### Training
- Config managed with Hydra (`conf/config.yaml`, composing `paths` / `data` / `model` / `training`).
- Default training config (`conf/training/base_training.yaml`): batch size 64, up to 300 epochs (min 25), LR 1e-5, Huber loss, early stopping (patience 50), gradient clipping.
- `src/train.py` runs a single model; `src/ensemble_train.py` runs a seeded ensemble of the same architecture.

## Final submission

The production inference config (`conf/inference/production.yaml`) points at the **`grouped_gat`** checkpoint trained on `2025-12-30/01-33-15`, run over the full training data (`conf/paths/full.yaml`) and evaluated on the temporal blind test set. Its predictions are written to `data/04_predictions/final_test_predictions.csv` — this is the file submitted for the competition.

`data/04_predictions/gin_predictions.csv` contains predictions from the `gin` architecture, kept alongside for comparison but not used as the final submission.

Final artifacts committed for reproducibility:
- `checkpoints/2025-12-30/01-33-15/` — winning `grouped_gat` model weights, scaler, and featurizer
- Other checkpoint runs under `checkpoints/` — intermediate experiments across the architectures above
- `expansion_tutorial.ipynb` — challenge walkthrough/tutorial notebook
