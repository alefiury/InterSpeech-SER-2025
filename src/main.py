import os
import re
import json
import argparse
from pprint import pprint

import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from models.pl_wrapper import PLWrapper

DEFAULT_SEED = 42
# Repository root (this file lives in <repo>/src/), so paths don't depend on the launch folder
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CHECKPOINT_DIR = "checkpoints"


class RunCheckpoint(ModelCheckpoint):
    """
    ModelCheckpoint that saves to <root_dir>/<logger run id>/.

    The run id (the wandb run id) is only known once the logger has started, so the
    folder is resolved in setup(). ModelCheckpoint.setup then broadcasts rank 0's
    folder to every GPU process, so all of them agree on it under DDP.
    """

    def __init__(self, root_dir: str, **kwargs):
        kwargs.pop("dirpath", None)
        super().__init__(dirpath=None, **kwargs)
        self.root_dir = root_dir

    def setup(self, trainer, pl_module, stage):
        if self.dirpath is None:
            run_id = str(trainer.logger.version) if trainer.logger is not None else "no_logger"
            self.dirpath = os.path.join(self.root_dir, run_id)
        super().setup(trainer, pl_module, stage)


def slash_free_checkpoint_filename(filename: str) -> str:
    """
    Turns e.g. "{epoch:02d}-{val/f1-score:.4f}" into
    "epoch={epoch:02d}-val_f1-score={val/f1-score:.4f}".

    Lightning's automatic "name=value" insertion copies the metric name into the file
    name, and a "/" there creates a sub-folder per checkpoint. The names are written
    explicitly instead (with "/" replaced by "_"), to be used with
    auto_insert_metric_name=False.
    """
    def label(match):
        name, fmt = match.group(1), match.group(2) or ""
        return f"{name.replace('/', '_')}={{{name}{fmt}}}"
    return re.sub(r"\{([^}:]+)(:[^}]*)?\}", label, filename)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config_path",
        required=True,
        type=str,
        help="YAML file with configurations"
    )
    parser.add_argument(
        "-g",
        "--gpu",
        default=0,
        type=int
    )
    # Only use this argument if you want to use multiple GPUs with DDP
    parser.add_argument(
        "-gpus",
        "--gpus",
        required=False,
        type=json.loads,
        default=None
    )
    parser.add_argument(
        "-ck",
        "--checkpoint-dir",
        required=False,
        type=str,
        default=None,
        help="Root folder for checkpoints (weights go to <root>/<run-id>/). Overrides "
             "model_checkpoint.dirpath in the config; defaults to <repo>/checkpoints. "
             "Relative paths are resolved from the repository root.",
    )
    parser.add_argument(
        "-s",
        "--seed",
        required=False,
        type=int,
        default=None,
        help="Random seed. Overrides 'seed' in the config; defaults to 42 if neither is set.",
    )

    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)

    # Seed python, numpy and torch (and every dataloader worker) before anything random
    # happens: model initialization, sampling, augmentation and dropout.
    seed = args.seed if args.seed is not None else config.get("seed", DEFAULT_SEED)
    seed = int(seed)
    config.seed = seed  # recorded in the wandb config and the checkpoint hyperparameters
    pl.seed_everything(seed, workers=True)
    print(f"Using seed: {seed}")

    # The title interpolates values such as ${model.model_name} ("microsoft/wavlm-large").
    # A "/" in it would create nested folders, so it becomes "-". Stored back resolved,
    # so wandb, the checkpoint hyperparameters and the output folder all use the same title.
    exp_title = str(config.title).replace("/", "-")
    config.title = exp_title

    tags = ["InterSpeech-SER-2025"]
    tags += config.tags  # add tags defined for experiments

    # WandbLogger creates the wandb run itself, on the rank-0 process only. (A separate
    # wandb.init() here would run once per GPU process under DDP and open extra runs.)
    logger = WandbLogger(
        project="InterSpeech-SER-2025",
        name=exp_title,
        tags=tags,
        entity=config.wandb_entity,
        config=OmegaConf.to_container(config, resolve=True),
    )

    # Checkpoints go to <checkpoint root>/<wandb run id>/
    checkpoint_cfg = OmegaConf.to_container(config["model_checkpoint"], resolve=True)
    checkpoint_root = args.checkpoint_dir or checkpoint_cfg.pop("dirpath", None) or DEFAULT_CHECKPOINT_DIR
    checkpoint_cfg.pop("dirpath", None)
    if not os.path.isabs(checkpoint_root):
        checkpoint_root = os.path.join(REPO_ROOT, checkpoint_root)
    if "filename" in checkpoint_cfg and checkpoint_cfg.get("auto_insert_metric_name", True):
        checkpoint_cfg["filename"] = slash_free_checkpoint_filename(checkpoint_cfg["filename"])
        checkpoint_cfg["auto_insert_metric_name"] = False
    print(f"Checkpoints: {checkpoint_root}/<run id>/{checkpoint_cfg.get('filename', '')}.ckpt")

    callbacks = [
        RunCheckpoint(root_dir=checkpoint_root, **checkpoint_cfg),
        LearningRateMonitor("step"),
    ]

    model = PLWrapper(config)

    pprint(model)

    if args.gpus is not None:
        print("Using multiple GPUs!")
        print(type(args.gpus), args.gpus)
        trainer = pl.Trainer(
            **config["trainer"],
            logger=logger,
            callbacks=callbacks,
            devices=args.gpus,
            # Some models register layers that a given config doesn't use (e.g. alternative
            # fusion blocks); plain DDP stops with an "unused parameters" error on those.
            strategy="ddp_find_unused_parameters_true",
            default_root_dir=os.path.join(checkpoint_root, exp_title)
        )
    else:
        trainer = pl.Trainer(
            **config["trainer"],
            logger=logger,
            callbacks=callbacks,
            devices=[args.gpu],
            default_root_dir=os.path.join(checkpoint_root, exp_title)
        )

    trainer.fit(model)


if __name__ == "__main__":
    main()
