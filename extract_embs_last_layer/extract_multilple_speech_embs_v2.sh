BASE_DIR="/hadatasets/aims/msp_podcast_2"
INPUT_DIR="Audios"

OUTPUT_DIR="/hadatasets/alef.ferreira/SER/DATASETS/msp/wavlm-large"

# WavLM
MODEL_NAME="/home/alef.ferreira/.cache/huggingface/hub/models--microsoft--wavlm-large/snapshots/c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"
echo "Extracting embeddings for model: $MODEL_NAME"

python3 extract_wavlm_embeddings_v2.py \
    -b=$BASE_DIR \
    -i=$INPUT_DIR \
    -o=$OUTPUT_DIR \
    -m=$MODEL_NAME