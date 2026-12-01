import wandb
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import pytorch_lightning as pl
import torch.nn.functional as F
from omegaconf import DictConfig
import numpy as np
from torch.optim import Adam, AdamW
from lightning.pytorch.utilities import grad_norm
from torch.utils.data import WeightedRandomSampler
from transformers import AutoTokenizer, AutoFeatureExtractor, WhisperFeatureExtractor
from torchmetrics import Accuracy, Precision, Recall, F1Score, MetricCollection, ConfusionMatrix
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix

# backward compatibility
try:
    from kornia.losses import FocalLoss, BinaryFocalLossWithLogits
except ImportError:
    FocalLoss = None

from models.factory import create_ser_model
from models.whispa_small import CACHE_DIR
from utils.schedulers import CosineWarmupLR, LinearLR
from utils.utils import build_dataloaders, get_classes_weights
from utils.dataloader import (
    DynamicCollate,
    DynamicAudioTextCollate,
    DynamicAudioTextSpeakerEmbCollate,
    XEUSNestCollate,
    EmbeddingCollate,
    LastLayerEmbeddingCollate,
    XEUSNestTextCollate,
    XEUSNestTextSpeakerEmbCollate,
    LastLayerEmbeddingTextCollate,
    LastLayerEmbeddingTextMelSpecCollate,
    BimodalEmbeddingCollate,
    BimodalEmbeddingMelSpecCollate,
    BimodalEmbeddingF0Collate,
    BimodalEmbeddingF0MelSpecCollate,
    DynamicAudioTextF0MelSpecCollate,
    DynamicTextCollate,
    WhiSPACollate
)


class PLWrapper(pl.LightningModule):
    def __init__(self, config: DictConfig, inference_mode: bool = False):
        super().__init__()
        self.save_hyperparameters(config)

        self.config = config

        self.model = create_ser_model(
            **config.model
        )

        # n_classes = config.data.num_classes
        # base_metrics = MetricCollection({
        #     "accuracy": Accuracy(task="multiclass", num_classes=n_classes),
        #     "precision": Precision(task="multiclass", average="macro", num_classes=n_classes),
        #     "recall": Recall(task="multiclass", average="macro", num_classes=n_classes),
        #     "f1-score": F1Score(task="multiclass", average="macro", num_classes=n_classes),
        # })

        # self.train_metrics = base_metrics.clone(prefix='train/')
        # self.val_metrics = base_metrics.clone(prefix='val/')

        # self.confusion_matrix = ConfusionMatrix(task="multiclass", num_classes=n_classes)

        self.train_preds = []
        self.train_targets = []

        self.val_preds = []
        self.val_targets = []

        if config.loss.name.lower() == "ce" and config.loss.get("use_weighted_loss", False) and not inference_mode:
            print("=========== Using weighted loss inside __init__! ===========")
            self.criterion = torch.nn.CrossEntropyLoss(
                weight=get_classes_weights(config)
            )

    def setup(self, stage: str):
        # Assign train/val datasets for use in dataloaders
        if stage == "fit":
            self.train_dataset, self.val_dataset = build_dataloaders(self.config)

            # Backward compatibility with previous config versions
            if "loss" not in self.config:
                self.config.loss = {}

            # When using mixup, we use BCEWithLogitsLoss (because we are working with hot-one-encoded targets)
            if self.config.data.get("mixup_alpha", 0.0) > 0.0:
                if self.config.loss.get("use_weighted_loss", False):
                    print("Using weighted loss!!!")
                    weights = get_classes_weights(self.config).to(self.device)
                else:
                    weights = None
                print(weights)
                if self.config.loss.get("name", "ce").lower() == "ce":
                    print("Using BCEWithLogitsLoss for Mixup!!!")
                    self.criterion = torch.nn.BCEWithLogitsLoss(weight=weights)
                elif self.config.loss.get("name", "ce").lower() == "focal":
                    print("Using BinaryFocalLossWithLogits for Mixup!!!")
                    self.criterion = BinaryFocalLossWithLogits(
                        alpha=self.config.loss.get("alpha", 0.5),
                        gamma=self.config.loss.get("gamma", 2.0),
                        reduction="mean",
                        weight=weights
                    )
                else:
                    raise ValueError(f"Invalid loss: {self.config.loss.name}")
            else:
                if self.config.loss.get("use_weighted_loss", False):
                    print("Using weighted loss")
                    weights = get_classes_weights(self.config).to(self.device)
                else:
                    weights = None
                print(f"Weights: {weights}", self.device)
                if self.config.loss.get("name", "ce").lower() == "ce":
                    print("Using CrossEntropyLoss")
                    if self.config.loss.get("label_smoothing", 0.0) > 0.0:
                        print("Using Label Smoothing!!!!!!!!!!!!!!!!!!!!")
                        self.criterion = torch.nn.CrossEntropyLoss(
                        weight=weights,
                        label_smoothing=self.config.loss.label_smoothing
                    )
                    else:
                        self.criterion = torch.nn.CrossEntropyLoss(
                            weight=weights
                        )
                elif self.config.loss.get("name", "ce").lower() == "focal":
                    print("Using Focal Loss")
                    self.criterion = FocalLoss(
                        alpha=self.config.loss.get("alpha", 0.5),
                        gamma=self.config.loss.get("gamma", 2.0),
                        reduction="mean",
                        weight=weights
                    )
                else:
                    raise ValueError(f"Invalid loss: {self.config.loss.name}")

    def N_power_ratio(self, ratio: float, n: int):
        """Compute the N-th power of a ratio.
        n = 1: linear
        n > 1: polynomial
        """
        print(f"Computing {n}-th power of {ratio} | Result: {ratio**n}")
        return ratio**n

    def compute_class_weights_for_epoch(self, epoch: int = None, direction: str = 'to_uniform', ratio_degree: int = 1):
        """
        Compute the class weights for the current epoch.
        This function linearly interpolates between the original weights and a uniform distribution.

        Args:
        """
        original_weights = get_classes_weights(self.config)

        r = float(epoch) / float(self.trainer.max_epochs)

        r_transformed = self.N_power_ratio(r, ratio_degree)

        new_weights = []

        if direction == 'to_uniform':
            for w in original_weights:
                new_w = (1.0 - r_transformed) * w + r_transformed * 1.0
                new_weights.append(new_w)
        elif direction == 'to_distribution':
            for w in original_weights:
                new_w = (1.0 - r_transformed) * 1.0 + r_transformed * w
                new_weights.append(new_w)
        else:
            raise ValueError(f"Invalid class_weight_direction: {direction}. Choose 'to_uniform' or 'to_distribution'.")
        return torch.tensor(new_weights, dtype=torch.float)

    def train_dataloader(self):
        """Return the training dataloader."""
        if self.config.model.model_type.lower() == "xeus" or self.config.model.model_type.lower() == "nest":
            collate_fn = XEUSNestCollate()
        elif self.config.model.model_type.lower() == "dynamic" or \
            self.config.model.model_type.lower() == "dynamic_audio":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.model_name)
            collate_fn = DynamicCollate(
                target_sr=self.config.data.target_sr,
                processor=processor,
            )
        elif self.config.model.model_type.lower() == "whispa":
            processor = WhisperFeatureExtractor.from_pretrained(
                self.config.model.token_generator_id,
                revision=self.config.model.token_generator_revision,
                cache_dir=str(CACHE_DIR),
            )
            collate_fn = WhiSPACollate(
                processor=processor,
                target_sr=self.config.data.target_sr,
            )
        elif self.config.model.model_type.lower() == "dynamic_text":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.model_name)
            collate_fn = DynamicTextCollate(
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "dynamic_audio_text" \
            or self.config.model.model_type.lower() == "dynamic_audio_text_melspec":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.audio_model_name)
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = DynamicAudioTextCollate(
                target_sr=self.config.data.target_sr,
                processor=processor,
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "dynamic_audio_text_speakeremb" \
            or self.config.model.model_type.lower() == "dynamic_audio_text_speakeremb_melspec":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.audio_model_name)
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = DynamicAudioTextSpeakerEmbCollate(
                target_sr=self.config.data.target_sr,
                processor=processor,
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "embedding":
            collate_fn = EmbeddingCollate()
        elif self.config.model.model_type.lower() == "last_layer_embedding":
            collate_fn = LastLayerEmbeddingCollate()
        elif self.config.model.model_type.lower() == "xeus_text":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = XEUSNestTextCollate(
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "xeus_text_speakeremb" \
            or self.config.model.model_type.lower() == "xeus_text_speakeremb_melspec":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = XEUSNestTextSpeakerEmbCollate(
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "last_layer_embedding_text":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = LastLayerEmbeddingTextCollate(text_tokenizer=text_tokenizer)
        elif self.config.model.model_type.lower() == "last_layer_embedding_text_melspec":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = LastLayerEmbeddingTextMelSpecCollate(text_tokenizer=text_tokenizer)
        elif self.config.model.model_type.lower() == "bimodal_embedding":
            collate_fn = BimodalEmbeddingCollate()
        elif self.config.model.model_type.lower() == "bimodal_embedding_melspec":
            collate_fn = BimodalEmbeddingMelSpecCollate()
        elif self.config.model.model_type.lower() == "bimodal_embedding_f0":
            collate_fn = BimodalEmbeddingF0Collate()
        elif self.config.model.model_type.lower() == "bimodal_embedding_f0_melspec":
            collate_fn = BimodalEmbeddingF0MelSpecCollate()
        elif self.config.model.model_type.lower() == "dynamic_audio_text_f0_melspec":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.audio_model_name)
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = DynamicAudioTextF0MelSpecCollate(
                processor=processor,
                text_tokenizer=text_tokenizer,
            )
        else:
            raise ValueError(f"Invalid model type: {self.config.model.model_type}")


        # Usage of balanced sampling
        if self.config.data.get("use_balanced_sampling", False):
            print("Using Balanced Sampling!")
            # Compute sample weights
            if self.config.data.get("use_balanced_sampling_scheduler", False):
                print("Using Balanced Sampling Scheduler!")
                print("Balanced Sampling direction: ", self.config.data.get("class_weight_direction", "to_uniform"))
                # Compute the class weights for the current epoch
                class_weights = self.compute_class_weights_for_epoch(
                    self.current_epoch,
                    direction=self.config.data.get("class_weight_direction", "to_uniform"),
                    ratio_degree=self.config.data.get("class_weight_ratio_degree", 1)
                )
                print(f"Class weights: {class_weights}")
            else:
                class_weights = get_classes_weights(self.config)
            # Apply weights to each sample
            sample_weights = [class_weights[t] for t in self.train_dataset.targets]
            sample_weights = torch.tensor(sample_weights, dtype=torch.float)
            # Create the sampler
            weighted_sampler = WeightedRandomSampler(
                weights=sample_weights, # weights here don't need to be normalized to sum to 1 (https://pytorch.org/docs/stable/data.html)
                num_samples=len(sample_weights),
                replacement=True # Sample with replacement (when a sample index is drawn for a row, it is put back in the pool)
            )

            return torch.utils.data.DataLoader(
                self.train_dataset,
                batch_size=self.config.train.batch_size,
                sampler=weighted_sampler, # sampler is used instead of shuffle
                num_workers=self.config.train.num_workers,
                pin_memory=True,
                collate_fn=collate_fn,
            )
        else:
            return torch.utils.data.DataLoader(
                self.train_dataset,
                batch_size=self.config.train.batch_size,
                shuffle=self.config.train.shuffle,
                num_workers=self.config.train.num_workers,
                pin_memory=True,
                collate_fn=collate_fn,
            )

    def val_dataloader(self):
        """Return the validation dataloader."""
        if self.config.model.model_type.lower() == "xeus" or self.config.model.model_type.lower() == "nest":
            collate_fn = XEUSNestCollate()
        elif self.config.model.model_type.lower() == "dynamic" or \
            self.config.model.model_type.lower() == "dynamic_audio":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.model_name)
            collate_fn = DynamicCollate(
                target_sr=self.config.data.target_sr,
                processor=processor,
            )
        elif self.config.model.model_type.lower() == "whispa":
            processor = WhisperFeatureExtractor.from_pretrained(
                self.config.model.token_generator_id,
                revision=self.config.model.token_generator_revision,
                cache_dir=str(CACHE_DIR),
            )
            collate_fn = WhiSPACollate(
                processor=processor,
                target_sr=self.config.data.target_sr,
            )
        elif self.config.model.model_type.lower() == "dynamic_text":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.model_name)
            collate_fn = DynamicTextCollate(
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "dynamic_audio_text" \
            or self.config.model.model_type.lower() == "dynamic_audio_text_melspec":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.audio_model_name)
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = DynamicAudioTextCollate(
                target_sr=self.config.data.target_sr,
                processor=processor,
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "dynamic_audio_text_speakeremb" \
            or self.config.model.model_type.lower() == "dynamic_audio_text_speakeremb_melspec":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.audio_model_name)
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = DynamicAudioTextSpeakerEmbCollate(
                target_sr=self.config.data.target_sr,
                processor=processor,
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "embedding":
            collate_fn = EmbeddingCollate()
        elif self.config.model.model_type.lower() == "last_layer_embedding":
            collate_fn = LastLayerEmbeddingCollate()
        elif self.config.model.model_type.lower() == "xeus_text":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = XEUSNestTextCollate(
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "xeus_text_speakeremb" \
            or self.config.model.model_type.lower() == "xeus_text_speakeremb_melspec":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = XEUSNestTextSpeakerEmbCollate(
                text_tokenizer=text_tokenizer,
            )
        elif self.config.model.model_type.lower() == "last_layer_embedding_text":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = LastLayerEmbeddingTextCollate(text_tokenizer=text_tokenizer)
        elif self.config.model.model_type.lower() == "last_layer_embedding_text_melspec":
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = LastLayerEmbeddingTextMelSpecCollate(text_tokenizer=text_tokenizer)
        elif self.config.model.model_type.lower() == "bimodal_embedding":
            collate_fn = BimodalEmbeddingCollate()
        elif self.config.model.model_type.lower() == "bimodal_embedding_melspec":
            collate_fn = BimodalEmbeddingMelSpecCollate()
        elif self.config.model.model_type.lower() == "bimodal_embedding_f0":
            collate_fn = BimodalEmbeddingF0Collate()
        elif self.config.model.model_type.lower() == "bimodal_embedding_f0_melspec":
            collate_fn = BimodalEmbeddingF0MelSpecCollate()
        elif self.config.model.model_type.lower() == "dynamic_audio_text_f0_melspec":
            processor = AutoFeatureExtractor.from_pretrained(self.config.model.audio_model_name)
            text_tokenizer = AutoTokenizer.from_pretrained(self.config.model.text_model_name)
            collate_fn = DynamicAudioTextF0MelSpecCollate(
                processor=processor,
                text_tokenizer=text_tokenizer,
            )
        else:
            raise ValueError(f"Invalid model type: {self.config.model.model_type}")
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.config.train.num_workers,
            pin_memory=True,
            collate_fn=collate_fn,
        )

    def num_training_steps(self) -> int:
        """
        Total number of optimizer steps for the whole fit.

        Lightning's estimate already accounts for max_steps, max_epochs, the number of
        devices, gradient accumulation and limit_train_batches. The step-wise schedulers
        are stepped once per optimizer step, so this is their horizon.
        """
        total_steps = int(self.trainer.estimated_stepping_batches)
        print("=" * 100)
        print(
            f"Estimated optimizer steps: {total_steps} | devices: {self.trainer.num_devices} "
            f"| accumulate_grad_batches: {self.trainer.accumulate_grad_batches}"
        )
        return total_steps

    def configure_optimizers(self):
        """Configures the optimizer and the learning rate scheduler."""
        max_num_steps = self.num_training_steps()

        print(f"Max number of steps: {max_num_steps}")

        opt_params = self.config.optimizer["params"]

        optimizer_kwargs = dict(
            lr=opt_params["learning_rate"],
            eps=opt_params["eps"],
            betas=opt_params["betas"],
            weight_decay=opt_params["weight_decay"],
        )

        # Optional separate learning rate for the pretrained backbone(s): when
        # "backbone_learning_rate" is set, every parameter whose name contains
        # "backbone" (backbone, audio_backbone, text_backbone, ...) gets it, and all
        # other parameters (the head) keep "learning_rate".
        # Without it, a single group with "learning_rate" is used, as before.
        lr_max = float(opt_params["learning_rate"])
        lr_min = float(opt_params.get("min_learning_rate", 1.0e-6))
        backbone_lr = opt_params.get("backbone_learning_rate")
        if backbone_lr is not None:
            backbone_lr = float(backbone_lr)
            backbone_params, head_params = [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                (backbone_params if "backbone" in name else head_params).append(param)
            param_groups = [
                {"params": head_params, "lr": lr_max, "name": "head"},
                {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
            ]
            # Drop empty groups (e.g. a frozen backbone)
            kept = [i for i, group in enumerate(param_groups) if group["params"]]
            param_groups = [param_groups[i] for i in kept]
            group_lr_max = [lr_max, backbone_lr]
            group_lr_min = [lr_min, float(opt_params.get("backbone_min_learning_rate", lr_min))]
            lr_max = [group_lr_max[i] for i in kept]
            lr_min = [group_lr_min[i] for i in kept]
            print(
                f"Head LR: {group_lr_max[0]} ({sum(p.numel() for p in head_params):,} params) | "
                f"Backbone LR: {backbone_lr} ({sum(p.numel() for p in backbone_params):,} params)"
            )
        else:
            param_groups = self.parameters()

        if self.config.optimizer.name.lower() == "adam":
            optimizer = Adam(param_groups, **optimizer_kwargs)
        elif self.config.optimizer.name.lower() == "adamw":
            optimizer = AdamW(param_groups, **optimizer_kwargs)
        else:
            raise ValueError(f"Invalid optimizer: {self.config.optimizer.name}")

        if not self.config.get("scheduler"):
            return optimizer

        scheduler_params = self.config.scheduler.get("params") or {}
        scheduler_name = self.config.scheduler.name.lower()

        if scheduler_name == "reducelronplateau":
            # Reacts to a validation metric, so it is stepped once per validation epoch
            monitor = scheduler_params.get("monitor", "val/loss")
            mode = scheduler_params.get("mode", "max" if monitor.endswith(("f1-score", "accuracy", "recall", "precision")) else "min")
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=mode,
                patience=int(scheduler_params.get("patience", 2)),
                factor=float(scheduler_params.get("factor", 0.9)),
                min_lr=opt_params.get("min_learning_rate", 1.0e-6),
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "epoch",
                    "frequency": 1,
                    "monitor": monitor,
                    # Fail loudly if the monitored metric is not logged (e.g. a typo in "monitor")
                    "strict": True,
                },
            }

        if scheduler_name == "cosinewarmuplr":
            scheduler = CosineWarmupLR(
                optimizer,
                lr_min=lr_min,
                lr_max=lr_max,
                warmup=int(scheduler_params.get("warmup_lr", max_num_steps * 0.05)),
                T_max=max_num_steps,
            )

        elif scheduler_name == "linearlr":
            scheduler = LinearLR(
                optimizer,
                start_factor=scheduler_params.get("start_factor", 1.0 / 3.0),
                end_factor=scheduler_params.get("end_factor", 1.0),
                total_iters=scheduler_params.get("total_iters", 5),
                last_epoch=scheduler_params.get("last_epoch", -1),
            )
        else:
            raise ValueError(f"Invalid scheduler: {self.config.scheduler.name}")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step"
            }
        }

    def forward(self, x, **kwargs):
        """Forward pass for the model."""
        return self.model(x, **kwargs)

    def on_before_optimizer_step(self, optimizer):
        """
        Used to log the gradients' norm during training.
        Useful for detecting gradient explosion/vanishing.
        """
        # Compute the 2-norm for each layer
        # If using mixed precision, the gradients are already unscaled here
        norms = grad_norm(self.model, norm_type=2)
        self.log_dict(norms)

    def training_step(self, train_batch, batch_idx):
        """Training step."""
        input_features, targets = train_batch

        out = self.forward(input_features)

        if isinstance(out, (tuple, list)) and len(out) == 2:
            logits, aux_loss = out
        else:
            logits, aux_loss = out, None

        ce_loss = self.criterion(logits, targets)

        loss = ce_loss

        if aux_loss is not None:
            w = float(getattr(self.config.loss, "cka_weight", 1.0))
            loss = ce_loss + w * aux_loss

            # optional logs
            self.log("train/cka_loss", aux_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log("train/ce_loss",  ce_loss,  on_step=True, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)

        if self.config.data.get("mixup_alpha", 0.0) > 0.0:
            targets = torch.argmax(targets, dim=1)

        # Get predictions
        preds = torch.argmax(logits, dim=1)
        # Store predictions and targets
        self.train_preds.append(preds.cpu().numpy())
        self.train_targets.append(targets.cpu().numpy())

        # # Update and log training metrics
        # metrics = self.train_metrics(logits, targets)
        # # Log metrics
        # self.log_dict(metrics, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        # Log training loss
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        return loss

    def validation_step(self, val_batch, batch_idx):
        """Validation step."""
        input_features, targets = val_batch

        out = self.forward(input_features)

        if isinstance(out, (tuple, list)) and len(out) == 2:
            logits, aux_loss = out
        else:
            logits, aux_loss = out, None

        ce_loss = self.criterion(logits, targets)

        loss = ce_loss

        if aux_loss is not None:
            w = float(getattr(self.config.loss, "cka_weight", 1.0))
            loss = ce_loss + w * aux_loss

            # optional logs
            self.log("val/cka_loss", aux_loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)
            self.log("val/ce_loss",  ce_loss,  on_step=True, on_epoch=True, prog_bar=False, logger=True, sync_dist=True)

        if self.config.data.get("mixup_alpha", 0.0) > 0.0:
            targets = torch.argmax(targets, dim=1)

        # Get predictions
        preds = torch.argmax(logits, dim=1)
        # Store predictions and targets
        self.val_preds.append(preds.cpu().numpy())
        self.val_targets.append(targets.cpu().numpy())

        # # Update and log validation metrics
        # metrics = self.val_metrics(logits, targets)
        # # Log metrics
        # self.log_dict(metrics, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        # Log validation loss
        self.log("val/loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        # Log confusion matrix
        # preds = torch.argmax(logits, dim=1)
        # self.confusion_matrix(preds, targets)

        return loss


    def _is_distributed(self) -> bool:
        return (
            self.trainer is not None
            and self.trainer.world_size > 1
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        )

    def _gather_from_ranks(self, local: np.ndarray) -> list:
        """Returns the arrays of every process, in rank order (just [local] on a single device)."""
        if not self._is_distributed():
            return [local]
        gathered = [None] * self.trainer.world_size
        torch.distributed.all_gather_object(gathered, local)
        return gathered

    def _gather_train_outputs(self):
        """All training predictions/targets of the epoch, from every GPU."""
        preds = np.concatenate(self._gather_from_ranks(np.concatenate(self.train_preds)))
        targets = np.concatenate(self._gather_from_ranks(np.concatenate(self.train_targets)))
        return preds, targets

    def _gather_val_outputs(self):
        """
        All validation predictions/targets from every GPU, in dataset order and
        without the samples Lightning duplicates to even out the GPUs.

        Under DDP the validation set is split by a DistributedSampler (shuffle=False):
        GPU r gets samples r, r+W, r+2W, ... of the dataset padded with its first
        samples up to a multiple of W (W = number of GPUs). Interleaving the per-GPU
        outputs restores dataset order, and cutting at len(dataset) drops the padding.
        """
        preds = self._gather_from_ranks(np.concatenate(self.val_preds))
        targets = self._gather_from_ranks(np.concatenate(self.val_targets))
        if len(preds) == 1:
            return preds[0], targets[0]
        if len({len(x) for x in preds}) != 1:
            # Unexpected sampler layout: fall back to plain concatenation (may keep duplicates)
            return np.concatenate(preds), np.concatenate(targets)
        n = len(self.val_dataset)
        preds = np.stack(preds, axis=1).reshape(-1)[:n]
        targets = np.stack(targets, axis=1).reshape(-1)[:n]
        return preds, targets

    def on_train_epoch_end(self):
        """Called at the end of the training epoch."""
        if self.train_preds and self.train_targets:
            # Predictions and targets of every GPU
            all_preds, all_targets = self._gather_train_outputs()

            # Compute metrics using sklearn
            train_accuracy = accuracy_score(all_targets, all_preds)
            train_precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
            train_recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
            train_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)

            # Log the metrics (identical on every GPU after the gather)
            self.log("train/accuracy", train_accuracy, prog_bar=True, logger=True, sync_dist=True)
            self.log("train/precision", train_precision, prog_bar=True, logger=True, sync_dist=True)
            self.log("train/recall", train_recall, prog_bar=True, logger=True, sync_dist=True)
            self.log("train/f1-score", train_f1, prog_bar=True, logger=True, sync_dist=True)

            if self.trainer.is_global_zero:
                cm = confusion_matrix(all_targets, all_preds)
                fig = self._plot_confusion_matrix(cm)
                self.logger.log_image(
                    "train/confusion_matrix",
                    [wandb.Image(fig, caption="Confusion Matrix")],
                    self.current_epoch
                )
                plt.close(fig)

            # Reset the lists for the next epoch
            self.train_preds = []
            self.train_targets = []

    def on_validation_epoch_end(self):
        # Compute metrics using sklearn
        if self.val_preds and self.val_targets:
            # Predictions and targets of every GPU, in dataset order, without padding duplicates
            all_preds, all_targets = self._gather_val_outputs()

            val_accuracy = accuracy_score(all_targets, all_preds)
            val_precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
            val_recall = recall_score(all_targets, all_preds, average='macro', zero_division=0)
            val_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)

            # Log the metrics (identical on every GPU after the gather, so the
            # checkpoint callback makes the same decision on all of them)
            self.log("val/accuracy", val_accuracy, prog_bar=True, logger=True, sync_dist=True)
            self.log("val/precision", val_precision, prog_bar=True, logger=True, sync_dist=True)
            self.log("val/recall", val_recall, prog_bar=True, logger=True, sync_dist=True)
            self.log("val/f1-score", val_f1, prog_bar=True, logger=True, sync_dist=True)

            if self.trainer.is_global_zero:
                cm = confusion_matrix(all_targets, all_preds)
                fig = self._plot_confusion_matrix(cm)
                self.logger.log_image(
                    "val/confusion_matrix",
                    [wandb.Image(fig, caption="Confusion Matrix")],
                    self.current_epoch
                )
                plt.close(fig)

            # Reset the lists for the next epoch
            self.val_preds = []
            self.val_targets = []

        if self.config.data.get("use_balanced_sampling", False) and self.config.data.get("use_balanced_sampling_scheduler", False):
            # Plot the class weights
            class_weights = self.compute_class_weights_for_epoch(
                self.current_epoch,
                direction=self.config.data.get("class_weight_direction", "to_uniform"),
                ratio_degree=self.config.data.get("class_weight_ratio_degree", 1)
            )
            if self.trainer.is_global_zero:
                fig = self._plot_class_weights(class_weights)
                self.logger.log_image(
                    "val/class_weights",
                    [wandb.Image(fig, caption="Class Weights")],
                    self.current_epoch
                )
                plt.close(fig)
        # Compute the confusion matrix
        # cm = self.confusion_matrix.compute().cpu().numpy()
        # # Reset confusion matrix for the next epoch
        # self.confusion_matrix.reset()
        # # Log confusion matrix as a figure
        # fig = self._plot_confusion_matrix(cm)
        # self.logger.log_image(
        #     "val/confusion_matrix",
        #     [wandb.Image(fig, caption="Confusion Matrix")],
        #     self.current_epoch
        # )
        # plt.close(fig)

    def _plot_layer_weights_bar_chart(self, layer_weights):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(range(len(layer_weights)), layer_weights)
        ax.set_xticks(range(len(layer_weights)))
        ax.set_xlabel("Layer")
        ax.set_ylabel("Weight")
        ax.set_title("Layer Weights")
        return fig

    def _plot_confusion_matrix(self, cm):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='g', cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted Labels")
        ax.set_ylabel("True Labels")
        ax.set_title("Confusion Matrix")
        return fig

    def _plot_class_weights(self, class_weights):
        original_y_max = get_classes_weights(self.config).max().item()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(range(len(class_weights)), class_weights)
        ax.set_xticks(range(len(class_weights)))
        plt.ylim(0, original_y_max)
        ax.set_xlabel("Class")
        ax.set_ylabel("Weight")
        ax.set_title("Class Weights")
        plt.title(f"Epoch {self.current_epoch}")
        return fig