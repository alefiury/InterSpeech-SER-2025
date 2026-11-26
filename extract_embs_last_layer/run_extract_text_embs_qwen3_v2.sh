python3 extract_text_embs_qwen3.py \
    --input-csv /hadatasets/alef.ferreira/SER/msp_parakeet_tdt_0.6b_v2_transcribed_metadata_v2.csv \
    --output-dir /hadatasets/alef.ferreira/SER/DATASETS/msp/Texts_qwen3_last_layer \
    --model-name /home/alef.ferreira/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 \
    --file-col FileName \
    --text-col Transcript \
    --max-length 512