# Conformal Co-Training Ensemble (CoCoTE) code

## Setup the project

- Create a folder `data`. Place the [Scania data](https://researchdata.se/en/catalogue/dataset/2024-34) in a `data/scania` folder
- Create a `scania_cache` folder to save the cache for the scania data to have the same set for each scania run and save data processing time
- Create a `checkpoints` folder to save the best checkpoints of each backbone models to reuse the final trained models
- Create a `outputs` folder to save the result of each run
- (Optional) Create a `scania_backbone_models` folder to save the backbone models trained in the separate supervised phase (only needed to reuse them across runs)

> [!TIP]
> You can choose other names for the given folders above. However, these names file are used for defaults runs, and they are already registered in [.gitignore](.gitignore) to avoid huge files tracking

## Run CoCoTE on Scania component X data

### Supervised phase for backbone models

> [!NOTE]
> This step is **optional**. CoCoTE already includes the supervised phase: when `run_train_scania.py` is run without `--pretrained-model-dir`, each backbone model is first trained from scratch on the labeled data, then the semi-supervised co-training starts.
>
> Running the supervised phase separately is only a way to **reuse the same trained backbone models across several experiments** (e.g. a hyperparameter sweep or a comparison of CoCoTE configurations). Every run then starts from the exact same initial models, and the supervised training is done once instead of once per run. This is how the backbone models of the paper were obtained.

```bash
CUDA_VISIBLE_DEVICES={gpu-id} python run_pretraining_scania.py \
  --pretraining-config scania/config/default/pretraining.json \
  --pretrained-model-dir scania_backbone_models  \
  --dataset-root data/scania \
  --dataset-cache-dir scania_cache
```

| Parameter | Required | Purpose |
|---|---|---|
| `--pretraining-config` | Yes | JSON config of the supervised phase (`dataset_params` and `model_params.models`), e.g. `scania/config/default/pretraining.json` |
| `--pretrained-model-dir` | Yes | Output folder for the trained backbone models. Must be missing or empty; if it already holds models trained with the same parameters nothing is done, with other parameters an error is raised |
| `--dataset-root` | Yes | Root folder of the Scania data files |
| `--dataset-cache-dir` | No | Folder of the Scania dataset cache (preprocessed splits) |
| `--force-load-from-cache` | No | Flag: load the splits as-is from `--dataset-cache-dir`; split-defining parameters come from the cache's `manifest.json` instead of the config |

### Semi-supervised phase for CoCoTE

#### CoCoTE with CNN & LSTM & Transformer

```bash
CUDA_VISIBLE_DEVICES={gpu-id} python run_train_scania.py \
  --model-version conformal_cotraining_ensemble \
  --config-path scania/config/conformal_cotraining_ensemble \
  --checkpoints-path checkpoints \
  --results-path outputs \
  --dataset-root data/scania \
  --dataset-cache-dir scania_cache \
  --pretrained-model-dir scania_backbone_models  \
  --force-load-from-cache \
  --run-name CoCoTE_run
```

> [!TIP]
> To train CoCoTE from scratch, with no separate supervised phase, remove the `--pretrained-model-dir` line. The backbone models are then trained on the labeled data at the start of the run.

| Parameter | Required | Purpose |
|---|---|---|
| `--model-version` | No | Model to train; only `conformal_cotraining_ensemble` is supported (default) |
| `--config-path` | Yes | Folder holding the `conformal_cotraining_ensemble.json` config (not the file itself), e.g. `scania/config/default` |
| `--checkpoints-path` | Yes | Folder where the trained models (`.pth`) are saved |
| `--results-path` | Yes | Folder where logs, run parameters and metrics are saved |
| `--dataset-root` | Yes | Root folder of the Scania data files |
| `--dataset-cache-dir` | Yes | Folder of the Scania dataset cache (preprocessed splits) |
| `--force-load-from-cache` | No | Flag: load the splits as-is from `--dataset-cache-dir`, never re-preprocess or overwrite them. Split-defining parameters come from the cache's `manifest.json`; only loader parameters (`num_workers`, `pin_memory`, `batch_size`, `shuffle_loader`, `return_sequence_label`) come from the config. Use it to compare models on the same set of vehicles |
| `--pretrained-model-dir` | No | Folder of the backbone models trained by `run_pretraining_scania.py`, used as the starting point of co-training. **Omit it to train the backbone models from scratch** within the run. When given, a missing/empty folder or one trained with other parameters raises an error |
| `--run-name` | No | Name of the run; when set, results and checkpoints go to a `<run-name>` subfolder of `--results-path` and `--checkpoints-path` |

Each run writes `log.txt`, `run_parameters.json` and the per-stage metrics CSV (`conformal_cotraining_ensemble-per-stage-scania.csv`) to `outputs/`, and the trained models (`.pth`) to `checkpoints/`.
