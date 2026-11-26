#!/bin/bash
TEST_METADATA_PATH="/hadatasets/alef.ferreira/SER/DATASETS/MSP/dataset_msp_test_1_transcripts_qwen_remap.csv"
FILENAME_COLUMN="FileName"
TARGET_COLUMN="EmoClass"
BASE_DIR="/hadatasets/aims/msp_podcast_2/Audios"

CONFIG_PATH="/hadatasets/alef.ferreira/SER/InterSpeech-SER-2025/config/bimodal-embeddings-wavlm-qwen3.yaml"
CHECKPOINT_PATH="/hadatasets/alef.ferreira/SER/InterSpeech-SER-2025/src/InterSpeech-SER-2025/ngylorh4/checkpoints/last.ckpt"

# CONFIG_PATH="/hadatasets/alef.ferreira/SER/InterSpeech-SER-2025/config/bimodal-embeddings-wavlm-qwen3-grl.yaml"
# CHECKPOINT_PATH="/hadatasets/alef.ferreira/SER/InterSpeech-SER-2025/src/InterSpeech-SER-2025/eg36is4s/checkpoints/last.ckpt"

GPU=0

BATCH_SIZE=1
NUM_WORKERS=12

# Run the Python script with the defined arguments
python eval/inference.py \
    -t "$TEST_METADATA_PATH" \
    --filename-column "$FILENAME_COLUMN" \
    --target-column "$TARGET_COLUMN" \
    --base-dir "$BASE_DIR" \
    -c "$CONFIG_PATH" \
    -g "$GPU" \
    -ck "$CHECKPOINT_PATH" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --filter-type "equal" \
    --output-dir "results_wavlm+qwen3-equal"