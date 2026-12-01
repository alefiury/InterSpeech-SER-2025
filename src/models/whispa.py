import torch

from models.modules import SERBaseModel
from models.whispa_small import WhiSPASmall


class SERWhiSPASmallModel(SERBaseModel):
    """SER classifier using WhiSPA Small features computed from raw audio."""

    def __init__(
        self,
        model_name: str = None,
        checkpoint_id: str = "Jarhatz/WhiSPA-V1-Small",
        checkpoint_revision: str = "fa3c9d2b15dfc170057f2414df2ef6f0faabe026",
        token_generator_id: str = "openai/whisper-small",
        token_generator_revision: str = "973afd24965f72e36ca33b3055d56a652f456b4d",
        backbone_revision: str = "abdf7c39ab9d0397620ccaea8974cc764cd0953e",
        language: str = "en",
        freeze_backbone: bool = False,
        output_dim: int = 1034,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if model_name is not None:
            checkpoint_id = model_name
        self.backbone = WhiSPASmall(
            checkpoint_id=checkpoint_id,
            checkpoint_revision=checkpoint_revision,
            token_generator_id=token_generator_id,
            token_generator_revision=token_generator_revision,
            backbone_revision=backbone_revision,
        )
        self.language = language
        self.output_dim = output_dim
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self._freeze_backbone()
            self.backbone.eval()

    def _freeze_backbone(self):
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def _get_embeddings(self, x):
        modality_input, genders = x
        input_features = modality_input["input_features"]
        attention_mask = modality_input.get("attention_mask")

        if self.freeze_backbone:
            with torch.no_grad():
                embeddings = self.backbone(
                    input_features,
                    attention_mask=attention_mask,
                    language=self.language,
                )
        else:
            embeddings = self.backbone(
                input_features,
                attention_mask=attention_mask,
                language=self.language,
            )

        # WhiSPA already pools the generated token sequence to one 1034-D vector.
        embeddings = embeddings.unsqueeze(1).unsqueeze(1)
        mask = torch.ones(
            embeddings.shape[0], 1, dtype=torch.bool, device=embeddings.device
        )
        return embeddings, genders, mask

    def _get_embedding_dim(self) -> int:
        return self.mlp.layers[0].in_features
