import argparse
import os

# Same as run_train_scania.py: needed by cuBLAS for deterministic algorithms, and must be set
# before CUDA initializes.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from scania.utils.utils_scania_pretraining import pretrain_scania


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the pretrained initial models used by run_train_scania.py "
            "(--pretrained-model-dir) for conformal_cotraining_ensemble."
        )
    )
    parser.add_argument(
        "--pretraining-config",
        required=True,
        help=(
            "Pretraining config JSON: dataset_params and model_params.models, same layout as "
            "conformal_cotraining_ensemble.json (e.g. scania/config/default/pretraining.json)"
        ),
    )
    parser.add_argument(
        "--pretrained-model-dir",
        required=True,
        help=(
            "Output folder. Must be missing or empty; if it already holds models generated with "
            "the same parameters nothing is done, with other parameters an error is raised."
        ),
    )
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Root directory of Scania data files",
    )
    parser.add_argument(
        "--dataset-cache-dir",
        default=None,
        help="Root directory of the cache to build Scania dataset",
    )
    parser.add_argument(
        "--force-load-from-cache",
        action="store_true",
        help=(
            "Pin the dataset to the cache in --dataset-cache-dir (split-defining params come from "
            "its manifest.json), as in run_train_scania.py."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    assert os.path.exists(args.pretraining_config), f"{args.pretraining_config} does not exist."
    assert os.path.exists(args.dataset_root), f"{args.dataset_root} does not exist."
    if args.force_load_from_cache:
        assert args.dataset_cache_dir is not None and os.path.exists(args.dataset_cache_dir), \
            f"--force-load-from-cache needs an existing --dataset-cache-dir, got {args.dataset_cache_dir}."

    pretrain_scania(
        pretraining_config_path=args.pretraining_config,
        pretrained_dir=args.pretrained_model_dir,
        dataset_root=args.dataset_root,
        dataset_cache_dir=args.dataset_cache_dir,
        force_load_from_cache=args.force_load_from_cache,
    )


if __name__ == "__main__":
    main()
