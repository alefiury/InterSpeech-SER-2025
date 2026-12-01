import os
import torch
import pandas as pd

from utils.dataloader import (
    DynamicDataset,
    DynamicAudioTextDataset,
    DynamicAudioTextSpeakerEmbDataset,
    EmbeddingDataset,
    LastLayerEmbeddingDataset,
    LastLayerEmbeddingTextDataset,
    LastLayerEmbeddingTextMelSpecDataset,
    BimodalEmbeddingDataset,
    BimodalEmbeddingMelSpecDataset,
    BimodalEmbeddingF0Dataset,
    BimodalEmbeddingF0MelSpecDataset,
    DynamicAudioTextF0MelSpecDataset,
    DynamicTextDataset
)


def load_split_metadata(dataset_cfg) -> pd.DataFrame:
    """
    Reads the metadata CSV of one entry of `datasets.train` / `datasets.val`.

    Optional keys let one metadata file hold every split:
        split_column: name of the column with the split of each row (e.g. "Split_Set")
        split_name:   the split(s) to keep, a single value (e.g. "Train") or a list
                      (e.g. ["Test1", "Test2"])
    Without them the whole file is used, as before.
    """
    data = pd.read_csv(dataset_cfg.metadata_path)

    split_column = dataset_cfg.get("split_column", None)
    split_name = dataset_cfg.get("split_name", None)
    if split_column is None and split_name is None:
        return data
    if split_column is None or split_name is None:
        raise ValueError(
            f"Dataset '{dataset_cfg.get('name', dataset_cfg.metadata_path)}': set both "
            f"'split_column' and 'split_name' (got split_column={split_column!r}, split_name={split_name!r})."
        )
    if split_column not in data.columns:
        raise ValueError(
            f"split_column '{split_column}' is not a column of {dataset_cfg.metadata_path}. "
            f"Columns: {list(data.columns)}"
        )

    names = [split_name] if isinstance(split_name, str) else [str(n) for n in split_name]
    available = data[split_column].astype(str)
    missing = [n for n in names if n not in set(available)]
    if missing:
        raise ValueError(
            f"split_name {missing} not found in column '{split_column}' of {dataset_cfg.metadata_path}. "
            f"Available splits: {sorted(available.unique())}"
        )

    # reset_index so row positions match the dataset's integer indexing
    data = data[available.isin(names)].reset_index(drop=True)
    print(f"Using split {names} of '{split_column}' in {dataset_cfg.metadata_path}: {len(data)} rows")
    return data


def add_targets(data: pd.DataFrame, target_column: str, label2id, split_label: str = "") -> pd.DataFrame:
    """
    Adds an integer "target" column from `target_column` using `label2id`.

    Rows whose label is not in label2id (e.g. MSP-Podcast's "X"/"O" for no annotator
    agreement, or empty labels) are dropped and reported. Unmapped labels would
    otherwise become NaN, which turns the whole column into floats and breaks the
    cross-entropy loss ("not implemented for 'Double'").
    """
    label2id = dict(label2id)
    if target_column not in data.columns:
        raise ValueError(f"target_column '{target_column}' not found. Columns: {list(data.columns)}")

    targets = data[target_column].map(label2id)
    unknown = targets.isna()
    if unknown.any():
        counts = data.loc[unknown, target_column].fillna("<empty>").astype(str).value_counts()
        print(
            f"[{split_label or 'data'}] dropping {int(unknown.sum())} of {len(data)} rows whose "
            f"'{target_column}' is not in label2id: {counts.to_dict()}"
        )
    data = data.loc[~unknown].copy()
    data["target"] = targets[~unknown].astype("int64")
    if data.empty:
        raise ValueError(f"[{split_label or 'data'}] no rows left after mapping '{target_column}' with label2id.")
    return data.reset_index(drop=True)


def build_dataloaders(config):
    """Builds the dataloader for the CAL-MOS model.

    Params:

    config (DictConfig): Configuration

    Returns:

    Tuple[DataLoader, DataLoader]: Train and validation dataloaders
    """
    train_data = load_split_metadata(config.datasets.train[0])
    val_data = load_split_metadata(config.datasets.val[0])

    # use map to build "target" column
    # Integer targets; rows with labels outside label2id are dropped (and reported)
    train_data = add_targets(train_data, config.datasets.train[0].target_column, config.data.label2id, "train")
    val_data = add_targets(val_data, config.datasets.val[0].target_column, config.data.label2id, "val")

    # check if "config.data.gender2id" exists
    # print("-"*100)
    # print(config.data)
    # print(hasattr(config.data, "gender2id"))
    # if hasattr(config.data, "gender2id"):
    #     print("Gender2id exists!")
    #     train_data["gender_id"] = train_data[config.datasets.train[0].gender_column].map(
    #         config.data.gender2id
    #     )
    #     val_data["gender_id"] = val_data[config.datasets.val[0].gender_column].map(
    #         config.data.gender2id
    #     )

    if config.model.model_type.lower() == "embedding":
        train_dataset = EmbeddingDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            use_seqaug=config.data.use_seqaug,
            data_type="train",
        )

        val_dataset = EmbeddingDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            data_type="val",
        )
    if config.model.model_type.lower() == "last_layer_embedding":
        train_dataset = LastLayerEmbeddingDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
        )

        val_dataset = LastLayerEmbeddingDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
        )
    elif config.model.model_type.lower() == "dynamic" \
            or config.model.model_type.lower() == "nest" \
            or config.model.model_type.lower() == "xeus" \
            or config.model.model_type.lower() == "whispa":
        train_dataset = DynamicDataset(
            data=train_data,
            base_dir=config.datasets.train[0].base_dir,
            filename_column=config.datasets.train[0].filename_column,
            # gender
            gender_column="gender_id",
            target_column="target",
            mixup_alpha=config.data.mixup_alpha,
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            data_type="train",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
            # background noise parameters
            use_background_noise=config.data.use_background_noise,
            background_noise_dir=config.data.background_noise_dir,
            background_noise_min_snr_in_db=config.data.background_noise_min_snr_in_db,
            background_noise_max_snr_in_db=config.data.background_noise_max_snr_in_db,
            background_noise_p=config.data.background_noise_p,
            # impulse response parameters
            use_rir=config.data.use_rir,
            rir_dir=config.data.rir_dir,
            rir_p=config.data.rir_p,
        )

        val_dataset = DynamicDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            # gender
            gender_column="gender_id",
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            mixup_alpha=config.data.mixup_alpha,
            data_type="val",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
        )
    elif config.model.model_type.lower() == "dynamic_audio_text" \
        or config.model.model_type.lower() == "xeus_text" \
            or config.model.model_type.lower() == "dynamic_audio_text_melspec":
        train_dataset = DynamicAudioTextDataset(
            data=train_data,
            base_dir=config.datasets.train[0].base_dir,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            # gender
            gender_column="gender_id",
            target_column="target",
            mixup_alpha=config.data.mixup_alpha,
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            data_type="train",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
            # background noise parameters
            use_background_noise=config.data.use_background_noise,
            background_noise_dir=config.data.background_noise_dir,
            background_noise_min_snr_in_db=config.data.background_noise_min_snr_in_db,
            background_noise_max_snr_in_db=config.data.background_noise_max_snr_in_db,
            background_noise_p=config.data.background_noise_p,
            # impulse response parameters
            use_rir=config.data.use_rir,
            rir_dir=config.data.rir_dir,
            rir_p=config.data.rir_p,
            # text augmentation parameters
            use_text_augmentation=config.data.use_text_augmentation,
            text_augmentation_p=config.data.text_augmentation_p,
        )

        val_dataset = DynamicAudioTextDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            # gender
            gender_column="gender_id",
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            mixup_alpha=config.data.mixup_alpha,
            data_type="val",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
        )
    elif config.model.model_type.lower() == "dynamic_audio_text_speakeremb" \
        or config.model.model_type.lower() == "dynamic_audio_text_speakeremb_melspec" \
        or config.model.model_type.lower() == "xeus_text_speakeremb" \
        or config.model.model_type.lower() == "xeus_text_speakeremb_melspec":
        train_dataset = DynamicAudioTextSpeakerEmbDataset(
            data=train_data,
            base_dir=config.datasets.train[0].base_dir,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            speakeremb_base_dir=config.datasets.train[0].speakeremb_base_dir,
            target_column="target",
            mixup_alpha=config.data.mixup_alpha,
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            data_type="train",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
            # background noise parameters
            use_background_noise=config.data.use_background_noise,
            background_noise_dir=config.data.background_noise_dir,
            background_noise_min_snr_in_db=config.data.background_noise_min_snr_in_db,
            background_noise_max_snr_in_db=config.data.background_noise_max_snr_in_db,
            background_noise_p=config.data.background_noise_p,
            # impulse response parameters
            use_rir=config.data.use_rir,
            rir_dir=config.data.rir_dir,
            rir_p=config.data.rir_p,
            # text augmentation parameters
            use_text_augmentation=config.data.use_text_augmentation,
            text_augmentation_p=config.data.text_augmentation_p,
        )

        val_dataset = DynamicAudioTextSpeakerEmbDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            speakeremb_base_dir=config.datasets.train[0].speakeremb_base_dir,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            mixup_alpha=config.data.mixup_alpha,
            data_type="val",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
        )

    elif config.model.model_type.lower() == "last_layer_embedding_text":
        train_dataset = LastLayerEmbeddingTextDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            transcript_column=config.datasets.train[0].transcript_column,
            gender_column="gender_id",
            base_dir=config.datasets.train[0].base_dir,
            data_type="train",
            # text augmentation parameters
            use_text_augmentation=config.data.use_text_augmentation,
            text_augmentation_p=config.data.text_augmentation_p,
            # SeqAug parameters
            use_seqaug=config.data.use_seqaug,
            seqaug_alpha=config.data.seqaug_alpha,
            seqaug_p=config.data.seqaug_p,
        )

        val_dataset = LastLayerEmbeddingTextDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            transcript_column=config.datasets.train[0].transcript_column,
            gender_column="gender_id",
            base_dir=config.datasets.train[0].base_dir,
            data_type="val",
        )

    elif config.model.model_type.lower() == "last_layer_embedding_text_melspec":
        train_dataset = LastLayerEmbeddingTextMelSpecDataset(
            data=train_data,
            target_sr=config.data.target_sr,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            transcript_column=config.datasets.train[0].transcript_column,
            gender_column="gender_id",
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            base_dir=config.datasets.train[0].base_dir,
            data_type="train",
            # text augmentation parameters
            use_text_augmentation=config.data.use_text_augmentation,
            text_augmentation_p=config.data.text_augmentation_p,
            # Random truncation parameters
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            # background noise parameters
            use_background_noise=config.data.use_background_noise,
            background_noise_dir=config.data.background_noise_dir,
            background_noise_min_snr_in_db=config.data.background_noise_min_snr_in_db,
            background_noise_max_snr_in_db=config.data.background_noise_max_snr_in_db,
            background_noise_p=config.data.background_noise_p,
            # impulse response parameters
            use_rir=config.data.use_rir,
            rir_dir=config.data.rir_dir,
            rir_p=config.data.rir_p,
        )

        val_dataset = LastLayerEmbeddingTextMelSpecDataset(
            data=val_data,
            target_sr=config.data.target_sr,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            transcript_column=config.datasets.train[0].transcript_column,
            gender_column="gender_id",
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            base_dir=config.datasets.train[0].base_dir,
            data_type="val",
        )

    elif config.model.model_type.lower() == "bimodal_embedding":
        train_dataset = BimodalEmbeddingDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            data_type="train",
            # SeqAug parameters (Optional)
            use_seqaug=config.data.use_seqaug,
            seqaug_alpha=config.data.seqaug_alpha,
            seqaug_p=config.data.seqaug_p,
            # Mixup parameters (Optional)
            mixup_alpha=config.data.get("mixup_alpha", 0.0),
        )

        val_dataset = BimodalEmbeddingDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            # Mixup parameters (Optional)
            mixup_alpha=config.data.get("mixup_alpha", 0.0),
            data_type="val",
        )
    elif config.model.model_type.lower() == "bimodal_embedding_melspec":
        train_dataset = BimodalEmbeddingMelSpecDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            target_sr=config.data.target_sr,
            # Random truncation parameters (Optional)
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            # SeqAug parameters (Optional)
            use_seqaug=config.data.use_seqaug,
            seqaug_alpha=config.data.seqaug_alpha,
            seqaug_p=config.data.seqaug_p,
            data_type="train",
        )

        val_dataset = BimodalEmbeddingMelSpecDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            target_sr=config.data.target_sr,
            data_type="val",
        )
    elif config.model.model_type.lower() == "bimodal_embedding_f0":
        train_dataset = BimodalEmbeddingF0Dataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            f0_base_dir=config.datasets.train[0].f0_base_dir,
            data_type="train",
            # SeqAug parameters (Optional)
            use_seqaug=config.data.use_seqaug,
            seqaug_alpha=config.data.seqaug_alpha,
            seqaug_p=config.data.seqaug_p,
        )

        val_dataset = BimodalEmbeddingF0Dataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            f0_base_dir=config.datasets.train[0].f0_base_dir,
            data_type="val",
        )
    elif config.model.model_type.lower() == "bimodal_embedding_f0_melspec":
        train_dataset = BimodalEmbeddingF0MelSpecDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            f0_base_dir=config.datasets.train[0].f0_base_dir,
            target_sr=config.data.target_sr,
            # Random truncation parameters (Optional)
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            # SeqAug parameters (Optional)
            use_seqaug=config.data.use_seqaug,
            seqaug_alpha=config.data.seqaug_alpha,
            seqaug_p=config.data.seqaug_p,
            data_type="train",
        )

        val_dataset = BimodalEmbeddingF0MelSpecDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            audio_base_dir=config.datasets.train[0].audio_base_dir,
            text_base_dir=config.datasets.train[0].text_base_dir,
            f0_base_dir=config.datasets.train[0].f0_base_dir,
            target_sr=config.data.target_sr,
            data_type="val",
        )
    elif config.model.model_type.lower() == "dynamic_audio_text_f0_melspec":
        train_dataset = DynamicAudioTextF0MelSpecDataset(
            data=train_data,
            base_dir=config.datasets.train[0].base_dir,
            f0_base_dir=config.datasets.train[0].f0_base_dir,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            # gender
            gender_column="gender_id",
            target_column="target",
            mixup_alpha=config.data.mixup_alpha,
            use_rand_truncation=config.data.use_rand_truncation,
            min_duration=config.data.min_duration,
            data_type="train",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
            # background noise parameters
            use_background_noise=config.data.use_background_noise,
            background_noise_dir=config.data.background_noise_dir,
            background_noise_min_snr_in_db=config.data.background_noise_min_snr_in_db,
            background_noise_max_snr_in_db=config.data.background_noise_max_snr_in_db,
            background_noise_p=config.data.background_noise_p,
            # impulse response parameters
            use_rir=config.data.use_rir,
            rir_dir=config.data.rir_dir,
            rir_p=config.data.rir_p,
            # text augmentation parameters
            use_text_augmentation=config.data.use_text_augmentation,
            text_augmentation_p=config.data.text_augmentation_p,
        )

        val_dataset = DynamicAudioTextF0MelSpecDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            f0_base_dir=config.datasets.train[0].f0_base_dir,
            gender_column="gender_id",
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            mixup_alpha=config.data.mixup_alpha,
            data_type="val",
            class_num=config.data.num_classes,
            target_sr=config.data.target_sr,
        )
    elif config.model.model_type.lower() == "dynamic_text":
        train_dataset = DynamicTextDataset(
            data=train_data,
            filename_column=config.datasets.train[0].filename_column,
            transcript_column=config.datasets.train[0].transcript_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            use_text_augmentation=config.data.use_text_augmentation,
            text_augmentation_p=config.data.text_augmentation_p,
            use_prompt=config.data.use_prompt,
            prompt_text=config.data.prompt_text,
        )

        val_dataset = DynamicTextDataset(
            data=val_data,
            filename_column=config.datasets.train[0].filename_column,
            target_column="target",
            base_dir=config.datasets.train[0].base_dir,
            transcript_column=config.datasets.train[0].transcript_column,
            use_prompt=config.data.use_prompt,
            prompt_text=config.data.prompt_text,
        )

    return train_dataset, val_dataset


def get_classes_weights(config):
    # Same rows as the training set (respects split_column / split_name)
    train_data = load_split_metadata(config.datasets.train[0])
    # use map to build "target" column
    # Same rows as the training set: labels outside label2id are dropped
    train_data = add_targets(train_data, config.datasets.train[0].target_column, config.data.label2id, "train")
    # Calculate class weights
    class_counts = train_data["target"].value_counts().to_dict()
    total_samples = len(train_data)
    class_weights = {cls: total_samples / count for cls, count in class_counts.items()}
    # sort class weights by class id
    class_weights = {k: v for k, v in sorted(class_weights.items(), key=lambda item: item[0])}
    # take only the values
    class_weights = list(class_weights.values())

    class_weights = torch.tensor(class_weights).float()
    return class_weights

def run_id_from_checkpoint(checkpoint_path: str) -> str:
    """
    Run id of a checkpoint, for all the layouts this project has used:
      checkpoints/<run_id>/epoch=05-step=1200-val_f1-score=0.6123.ckpt   (current)
      checkpoints/<run_id>/last.ckpt                                     (current)
      <root>/<run_id>/checkpoints/last.ckpt                              (older runs)
      <root>/<run_id>/checkpoints/epoch=05-val/f1-score=0.6123.ckpt      (older runs)
    """
    parts = os.path.normpath(os.path.abspath(checkpoint_path)).split(os.sep)
    parent = parts[-2] if len(parts) > 1 else ""
    grandparent = parts[-3] if len(parts) > 2 else ""
    # Older runs: "/" in the metric name put each checkpoint in a "...-val/" sub-folder
    # (wandb run ids never end in "-val", so this doesn't match the current layout)
    if grandparent == "checkpoints" and parent.endswith("-val") and len(parts) > 3:
        return parts[-4]
    # Older runs: <run_id>/checkpoints/<file>
    if parent == "checkpoints" and grandparent:
        return grandparent
    # Current layout: <root>/<run_id>/<file>
    return parent
