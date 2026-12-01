import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperModel


DEFAULT_CHECKPOINT_ID = "Jarhatz/WhiSPA-V1-Small"
DEFAULT_CHECKPOINT_REVISION = "fa3c9d2b15dfc170057f2414df2ef6f0faabe026"
DEFAULT_TOKEN_GENERATOR_ID = "openai/whisper-small"
DEFAULT_TOKEN_GENERATOR_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
DEFAULT_BACKBONE_REVISION = "abdf7c39ab9d0397620ccaea8974cc764cd0953e"

# Share model files between experiment clones in the Negation_bias workspace.
DEFAULT_HF_HOME = Path(__file__).resolve().parents[3] / ".cache" / "huggingface"
HF_HOME = Path(os.environ.get("HF_HOME", DEFAULT_HF_HOME))
CACHE_DIR = Path(os.environ.get("HF_HUB_CACHE", HF_HOME / "hub"))


class WhiSPASmall(torch.nn.Module):
    """Published WhiSPA V1 Small audio representation, computed online."""

    def __init__(
        self,
        checkpoint_id=DEFAULT_CHECKPOINT_ID,
        checkpoint_revision=DEFAULT_CHECKPOINT_REVISION,
        token_generator_id=DEFAULT_TOKEN_GENERATOR_ID,
        token_generator_revision=DEFAULT_TOKEN_GENERATOR_REVISION,
        backbone_revision=DEFAULT_BACKBONE_REVISION,
    ):
        super().__init__()
        config_path = hf_hub_download(
            repo_id=checkpoint_id,
            filename="config.json",
            revision=checkpoint_revision,
            cache_dir=str(CACHE_DIR),
        )
        with open(config_path, encoding="utf-8") as config_file:
            config = json.load(config_file)

        # WhiSPA Small aligns against Whisper Medium; Whisper Small generates tokens.
        backbone_config = WhisperConfig.from_pretrained(
            config["whisper_model_id"],
            revision=backbone_revision,
            cache_dir=str(CACHE_DIR),
        )
        with torch.device("meta"):
            self.whisper_model = WhisperModel(backbone_config)
            self.linear = torch.nn.Linear(config["emb_dims"], config["emb_dims"])
            self.projection = torch.nn.Linear(config["emb_dims"], config["n_new_dims"])

        weights_path = hf_hub_download(
            repo_id=checkpoint_id,
            filename="pytorch_model.bin",
            revision=checkpoint_revision,
            cache_dir=str(CACHE_DIR),
        )
        weights = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
        self.load_state_dict(
            {name: weights[name] for name in self.state_dict()},
            assign=True,
        )
        del weights

        # This model only supplies discrete decoder inputs. Keep it frozen and out
        # of this module's state_dict so SER checkpoints do not duplicate its weights.
        token_generator = WhisperForConditionalGeneration.from_pretrained(
            token_generator_id,
            revision=token_generator_revision,
            cache_dir=str(CACHE_DIR),
        )
        token_generator.requires_grad_(False)
        token_generator.eval()
        object.__setattr__(self, "_token_generator", token_generator)

    def forward(self, input_features, attention_mask=None, language="en"):
        token_generator = self._token_generator
        token_generator.to(input_features.device)
        token_generator.eval()

        generation_args = {"task": "transcribe"}
        if language:
            generation_args["language"] = language
        with torch.no_grad():
            tokens = token_generator.generate(
                input_features,
                attention_mask=attention_mask,
                **generation_args,
            )

        # Whisper uses EOS as its padding token. Keep the first EOS and mask
        # tokens appended after the sequence ends.
        eos = tokens.eq(token_generator.generation_config.eos_token_id).long()
        token_mask = (eos.cumsum(dim=1) - eos).eq(0)
        states = self.whisper_model(
            input_features,
            decoder_input_ids=tokens,
            decoder_attention_mask=token_mask,
            use_cache=False,
        ).last_hidden_state
        pooled = states.masked_fill(~token_mask.unsqueeze(-1), 0).sum(
            dim=1, dtype=torch.float32
        )
        pooled = pooled / token_mask.sum(dim=1, keepdim=True).clamp_min(1)
        embedding = self.linear(pooled.to(states.dtype)).tanh()
        psychological = self.projection(embedding).tanh()
        return torch.cat((embedding, psychological), dim=-1)
