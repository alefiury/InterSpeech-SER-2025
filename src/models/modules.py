from typing import List, Tuple, Optional
from abc import ABC, abstractmethod

import torch
from torch import nn
import torch.nn.init as init
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

# Backward compatibility
try:
    from espnet2.tasks.ssl import SSLTask
except ImportError:
    SSLTask = None

# Backward compatibility
try:
    from nemo.collections.asr.models import EncDecDenoiseMaskedTokenPredModel
except ImportError:
    EncDecDenoiseMaskedTokenPredModel = None

from models.ced.ced_finetuning import FineTuneCED


ACTIVATIONS_FUNCS = {
    "relu": nn.ReLU(),
    "gelu": nn.GELU(),
    "leaky_relu": nn.LeakyReLU(),
}


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor] = None, dim: int = 1) -> torch.Tensor:
    """
    Mean of `x` over the time axis `dim`, ignoring padded positions.

    Args:
        x: Tensor whose time axis is `dim` (e.g. [B,T,F] with dim=1, or [B,L,T,F] with dim=2).
        mask: [B,T] tensor, 1/True for valid frames and 0/False for padding. If None,
            a plain mean is taken.
    """
    if mask is None:
        return x.mean(dim=dim)
    # Reshape [B,T] so it broadcasts against x along `dim`
    shape = [mask.shape[0]] + [1] * (dim - 1) + [mask.shape[1]] + [1] * (x.dim() - dim - 1)
    mask = mask.to(x.dtype).view(shape)
    return (x * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1.0)


def lengths_to_mask(lengths: torch.Tensor, max_length: int) -> torch.Tensor:
    """Builds a [B,T] boolean mask (True = valid) from per-sample lengths."""
    return torch.arange(max_length, device=lengths.device)[None, :] < lengths[:, None]


def masked_softmax(scores: torch.Tensor, mask: Optional[torch.Tensor] = None, dim: int = 1) -> torch.Tensor:
    """
    Softmax over the time axis `dim` that gives zero weight to padded positions.

    Args:
        scores: Tensor whose time axis is `dim` (e.g. [B,T] or [B,T,F] with dim=1,
            or [B,Tq,Tk] with dim=-1 for attention over keys).
        mask: [B,T] tensor (1/True = valid) aligned with axis `dim`. If None,
            a plain softmax is taken.
    """
    if mask is None:
        return F.softmax(scores, dim=dim)
    dim = dim % scores.dim()
    shape = [mask.shape[0]] + [1] * (dim - 1) + [mask.shape[1]] + [1] * (scores.dim() - dim - 1)
    valid = mask.bool().view(shape)
    scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
    return F.softmax(scores, dim=dim)


def key_padding_mask(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Converts a [B,T] validity mask (True = valid) to PyTorch's key_padding_mask (True = pad)."""
    return None if mask is None else ~mask.bool()


def run_rnn(rnn: nn.Module, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Runs a batch_first LSTM/GRU and returns its per-step outputs [B,T,H].

    With a mask, the sequences are packed so padded steps don't feed the
    recurrence (this matters most for the backward direction of a BiLSTM/BiGRU).
    Outputs at padded steps are zeros. Works with any padding layout: if the
    valid steps are not at the start of each row (e.g. a left-padding tokenizer),
    they are moved to the front, in order, for the RNN and moved back afterwards.
    """
    if mask is None:
        return rnn(x)[0]
    valid = mask.bool()
    T = x.shape[1]
    lengths = valid.long().sum(dim=1)
    right_padded = torch.equal(valid, lengths_to_mask(lengths, T))

    if not right_padded:
        # Stable sort puts the valid steps first while keeping their order
        order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)  # [B,T]
        x = torch.gather(x, 1, order.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

    packed = nn.utils.rnn.pack_padded_sequence(
        x, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
    )
    out, _ = rnn(packed)
    out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=T)

    if not right_padded:
        # Put every output back at the position of the input step it came from
        inverse = torch.argsort(order, dim=1)
        out = torch.gather(out, 1, inverse.unsqueeze(-1).expand(-1, -1, out.shape[-1]))
    return out


def get_attention_mask(inputs) -> Optional[torch.Tensor]:
    """Returns the `attention_mask` of a tokenizer/processor output, if any."""
    return inputs.get("attention_mask") if hasattr(inputs, "get") else None


def get_frame_mask(backbone: nn.Module, inputs, num_frames: int) -> Optional[torch.Tensor]:
    """
    Builds a [B,T] mask for the hidden states of a HuggingFace backbone.

    - Text models: the tokenizer attention_mask already matches the token axis.
    - Speech models (wav2vec2/HuBERT/WavLM): the sample-level attention_mask is
      downsampled to frame level with the backbone's own helper.
    - Whisper: the mel-frame attention_mask (3000 frames for 30 s) is downsampled
      by the encoder's stride (2) to its 1500 output frames.
    Returns None when no mask is available (e.g. feature extractors that don't
    return an attention_mask).
    """
    attention_mask = get_attention_mask(inputs)
    if attention_mask is None:
        return None
    if attention_mask.shape[-1] == num_frames:
        return attention_mask
    to_frames = getattr(backbone, "_get_feature_vector_attention_mask", None)
    if to_frames is not None:
        return to_frames(num_frames, attention_mask)
    # Encoders with a fixed integer stride over the input frames (e.g. Whisper)
    if attention_mask.shape[-1] % num_frames == 0:
        stride = attention_mask.shape[-1] // num_frames
        return attention_mask[:, ::stride]
    return None


def xeus_encode(
    backbone: nn.Module,
    wavs: torch.Tensor,
    wav_lengths: torch.Tensor,
    frozen: bool,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    Runs an XEUS (ESPnet SSL) encoder and returns its per-layer hidden states
    ([B,T,F] each) and a [B,T] padding mask for them.

    The frame lengths come from the encoder output when it provides them;
    otherwise they are derived from the waveform lengths, since the encoder
    downsamples every clip by the same factor.
    """
    with torch.set_grad_enabled(torch.is_grad_enabled() and not frozen):
        outputs = backbone.encode(wavs, wav_lengths, use_mask=False, use_final_output=False)
    hidden_states = outputs[0]
    num_frames = hidden_states[-1].shape[1]

    frame_lengths = None
    if len(outputs) > 1 and isinstance(outputs[1], torch.Tensor) \
            and outputs[1].dim() == 1 and outputs[1].shape[0] == wavs.shape[0]:
        frame_lengths = outputs[1]
    if frame_lengths is None:
        frame_lengths = torch.ceil(wav_lengths.float() * num_frames / wavs.shape[-1]).long()
    frame_lengths = frame_lengths.to(wavs.device).clamp(min=1, max=num_frames)
    return hidden_states, lengths_to_mask(frame_lengths, num_frames)


class FrozenBackboneMixin:
    """
    Keeps frozen backbones in eval mode.

    Lightning calls `model.train()` at the start of fitting and after every
    validation loop, which would re-enable dropout in backbones that were only
    put in eval mode once in `__init__`.
    """
    _FROZEN_BACKBONES = (
        ("freeze_backbone", "backbone"),
        ("freeze_audio_backbone", "audio_backbone"),
        ("freeze_text_backbone", "text_backbone"),
    )

    def train(self, mode: bool = True):
        super().train(mode)
        for flag, name in self._FROZEN_BACKBONES:
            if getattr(self, flag, False) and hasattr(self, name):
                getattr(self, name).eval()
        return self


def swish(x: torch.Tensor) -> torch.Tensor:
    """
    Swish_{β=1}(x) = x * sigmoid(x),
    following Ramachandran et al. (2017).
    """
    return x * torch.sigmoid(x)


class CKALoss(nn.Module):
    def __init__(self):
        super().__init__()

    def centering(self, K):
        """
        Centers the kernel matrix K using the centering matrix H = I - (1/n)11^T
        Args:
            K: Kernel matrix of shape [n x n]
        Returns:
            Centered kernel matrix
        """
        n = K.shape[0]
        H = torch.eye(n, device=K.device) - (1.0/n) * torch.ones((n, n), device=K.device)
        return H @ K @ H

    def forward(self, wav_features, rob_features):
        """
        Compute CKA loss between WavLM and RoBERTa features. This is not the frame-level output of WavLM and RoBERTa, it needs to be any kind of aggregation (attention pooling, mean pooling, etc)
        Args:
            wav_features: WavLM features after transformer [batch_size x hidden_dim]
            rob_features: RoBERTa features after transformer [batch_size x hidden_dim]
        Returns:
            CKA loss
        """
        # Compute Gram matrices
        K = wav_features @ wav_features.T  # [batch_size x batch_size]
        L = rob_features @ rob_features.T  # [batch_size x batch_size]

        # Center Gram matrices
        K_centered = self.centering(K)
        L_centered = self.centering(L)

        # Compute HSIC
        HSIC_KL = torch.trace(K_centered @ L_centered)
        HSIC_KK = torch.trace(K_centered @ K_centered)
        HSIC_LL = torch.trace(L_centered @ L_centered)

        # Compute CKA
        epsilon = 1e-8  # Small constant for numerical stability
        CKA = HSIC_KL / (torch.sqrt(HSIC_KK * HSIC_LL) + epsilon)

        # Return loss
        return CKA


class MLP_SwiGLU(nn.Module):
    def __init__(
        self,
        input_size: int = 1024,
        hidden_dim: int = 512,
        output_size: int = 8,
        dropout: float = 0.1
    ):
        """
        Implements one layer of: (Swish(xW) * (xV)) * W2
        """
        super().__init__()

        # Two "parallel" linear transforms: W and V
        self.W = nn.Linear(input_size, hidden_dim)
        self.V = nn.Linear(input_size, hidden_dim)
        # Final linear transform W2
        self.W2 = nn.Linear(hidden_dim, output_size)
        # Dropout (optional)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        FFN_SwiGLU(x) = (Swish(xW) * xV) * W2
        """
        w_out = self.W(x)
        v_out = self.V(x)
        gated = swish(w_out) * v_out
        gated = self.dropout(gated)
        out = self.W2(gated)

        return out


class MLPBase(nn.Module):
    def __init__(
        self,
        input_size: int = 768,
        hidden_dim: int = 1024,
        num_layers: int = 2,
        output_size: int = 8,
        dropout: float = 0.1,
        activation_func: str = "relu",
    ) -> None:
        super().__init__()

        # Validate and set the activation function
        activation_func = activation_func.lower()
        if activation_func not in ACTIVATIONS_FUNCS:
            raise ValueError(
                f"Unsupported activation function: {activation_func}. "
                f"Supported activations are: {list(ACTIVATIONS_FUNCS.keys())}"
            )
        self.activation_func = activation_func
        activation_layer = ACTIVATIONS_FUNCS[self.activation_func]

        layers: List[nn.Module] = []
        current_dim = input_size

        for _ in range(num_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(activation_layer)
            layers.append(nn.Dropout(dropout))
            current_dim = hidden_dim

        layers.append(nn.Linear(current_dim, output_size))
        self.layers = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """
        Initializes the weights of linear layers based on the activation function:
        ReLU/GELU: Kaiming (He) initialization with a=0, Leaky ReLU: Kaiming (He) initialization with a=0.01
        Biases are initialized to zeros.
        """
        for module in self.layers:
            if isinstance(module, nn.Linear):
                if self.activation_func in ["relu", "gelu"]:
                    # Kaiming initialization with a=0
                    init.kaiming_uniform_(module.weight, a=0, nonlinearity="relu")
                elif self.activation_func == "leaky_relu":
                    # Kaiming initialization with a=0.01
                    init.kaiming_uniform_(module.weight, a=0.01, nonlinearity="leaky_relu")
                if module.bias is not None:
                    init.zeros_(module.bias)

    def forward(self, x):
        logits = self.layers(x)
        return logits


class Pooling(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError


class AttentiveStatisticsPooling(Pooling):
    """
    AttentiveStatisticsPooling
    Paper: Attentive Statistics Pooling for Deep Speaker Embedding
    https://arxiv.org/pdf/1803.10963.pdf

    Input:
    x: (batch_size, T, feat_dim)
    Output:
    (batch_size, feat_dim*2)
    """
    def __init__(self, input_size):
        super().__init__()
        self._indim = input_size
        self.sap_linear = nn.Linear(input_size, input_size)
        self.attention = nn.Parameter(torch.FloatTensor(input_size, 1))
        torch.nn.init.normal_(self.attention, mean=0, std=1)

    def forward(self, xs, mask: Optional[torch.Tensor] = None):
        """
        Args:
            xs: Input tensor of shape (batch_size, T, feat_dim)
            mask: Optional (batch_size, T) padding mask (1 = valid); padded
                frames get zero attention weight
        Returns:
            Pooled features of shape (batch_size, feat_dim*2)
        """
        # Calculate attention weights
        h = torch.tanh(self.sap_linear(xs))
        w = torch.matmul(h, self.attention).squeeze(dim=2)
        w = masked_softmax(w, mask, dim=1).unsqueeze(2)

        # Calculate weighted mean
        mu = torch.sum(xs * w, dim=1)
        # Calculate weighted standard deviation
        rh = torch.sqrt((torch.sum((xs**2) * w, dim=1) - mu**2).clamp(min=1e-5))
        # Concatenate mean and standard deviation
        pooled = torch.cat((mu, rh), dim=1)
        return pooled


class MoLGating(nn.Module):
    """
    Mixture-of-Layers router that decides how to weigh the layers.
    Two modes:
      - Full Weighted Sum (use_top_k=False):
          Weighted sum across all layers according to a gating distribution.
      - Top-K Weighted Sum (use_top_k=True):
          Keep only the top-k layers per sample, re-normalize among them, and
          do a weighted sum. Layers not in top-k get zero weight.
    Args:
        num_feature_layers (int): Number of layers (experts) available.
        gate_input_dim (int): Dimension of the input to the gating network.
        gate_hidden_dim (int): Hidden dimension in the gating MLP.
        use_top_k (bool): Whether to pick top_k layers or use all layers.
        top_k (int): Number of layers to pick per example if use_top_k=True.
    """
    def __init__(
        self,
        num_feature_layers: int = 25,
        feature_dim: int = 1024,
        gate_hidden_dim: int = 1024,
        use_top_k: bool = False,
        top_k: int = 1,
    ):
        super().__init__()
        self.top_k = top_k
        self.use_top_k = use_top_k
        self.num_feature_layers = num_feature_layers

        self.self_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, num_feature_layers)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Shape [B, L, T, F].
                B = batch size
                L = number of layers (experts)
                T = sequence length
                F = feature dimension
            mask: Optional [B, T] padding mask (1 = valid)

        Returns:
            If self.use_top_k == True:
                Weighted sum of top-K layers => shape [B, F].
            Else:
                Weighted sum of all L layers => shape [B, F].
        """
        B, NUM_LAYERS, SEQ_LEN, FEAT_DIM = x.shape
        x = masked_mean(x, mask, dim=2)  # [B, NUM_LAYERS, FEAT_DIM]

        att_agg = self.self_attn(x, x, x)[0] # [B, NUM_LAYERS, FEAT_DIM]
        gating_input = att_agg.mean(dim=1)  # [B, FEAT_DIM]

        gate_logits = self.gate_network(gating_input)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # Use top-k layers
        if self.use_top_k:
            topk_vals, topk_idx = torch.topk(gate_probs, self.top_k, dim=-1)
            # Re-normalization among top-k
            topk_sum = topk_vals.sum(dim=-1, keepdim=True)
            topk_probs = topk_vals / topk_sum  # shape => [B, top_k]
            new_gate = torch.zeros_like(gate_probs)
            new_gate.scatter_(dim=-1, index=topk_idx, src=topk_probs)
            final_probs = new_gate
        else:
            # Use all layers
            final_probs = gate_probs # shape [B, NUM_LAYERS]

        final_probs_expanded = final_probs.unsqueeze(-1).expand(-1, NUM_LAYERS, FEAT_DIM)  # [B, NUM_LAYERS, FEAT_DIM]
        # Weighted sum across NUM_LAYERS
        weighted_sum = (x * final_probs_expanded).sum(dim=1) # shape [B, FEAT_DIM]
        return weighted_sum


class SERBaseModel(FrozenBackboneMixin, nn.Module, ABC):
    """
    Base Model for SER that handles:
    - MLP initialization
    - Layer weight strategy: 'per_layer', 'weighted_sum', 'transformer'
    - Pooling strategy: 'mean' or 'attpool' (attpool only with per_layer)
    """

    def __init__(
        self,
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        layer_weight_strategy: str = "per_layer", # "per_layer" or "weighted_sum"
        num_feature_layers: int = 25,
        specific_layer_idx: int = -1,
        pooling_strategy: str = "mean", # "mean" or "attpool"
        # routing parameters
        gate_hidden_dim: Optional[int] = 1024,
        use_top_k: Optional[bool] = False,
        top_k: Optional[int] = 3,
        # gender information
        use_gender_emb: bool = False,
        gender_embedding_dim: int = 16,
    ):
        super().__init__()
        self.gender_encoder = None
        if use_gender_emb:
            print("Using Gender Embedding!")
            self.gender_encoder = nn.Embedding(num_embeddings=2, embedding_dim=gender_embedding_dim)
            mlp_input_dim = mlp_input_dim + gender_embedding_dim

        self.mlp = MLPBase(
            input_size=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            num_layers=mlp_num_layers,
            output_size=mlp_output_size,
            dropout=mlp_dropout,
            activation_func=mlp_activation_func,
        )

        self.layer_weight_strategy = layer_weight_strategy
        self.num_feature_layers = num_feature_layers
        self.specific_layer_idx = specific_layer_idx
        self.pooling_strategy = pooling_strategy

        # Validate layer_weight_strategy
        if layer_weight_strategy == "weighted_sum" or layer_weight_strategy == "weighted_sum_2":
            self.layer_weights = nn.ParameterList(
                [nn.Parameter(torch.zeros(1)) for _ in range(num_feature_layers)]
            )
        elif layer_weight_strategy == "routing":
            self.mol_gating = MoLGating(
                num_feature_layers=num_feature_layers,
                feature_dim=mlp_input_dim,
                gate_hidden_dim=gate_hidden_dim,
                use_top_k=use_top_k,
                top_k=top_k,
            )
        elif layer_weight_strategy == "per_layer":
            if specific_layer_idx < 0:
                specific_layer_idx = num_feature_layers - 1
            self.specific_layer_idx = specific_layer_idx
        else:
            raise ValueError(f"Invalid layer weight strategy: {layer_weight_strategy}, choose 'per_layer' or 'weighted_sum'.")

        if pooling_strategy not in ["mean", "attpool"]:
            raise ValueError(
                f"Invalid pooling strategy: {pooling_strategy}. Choose 'mean' or 'attpool'."
            )

        if layer_weight_strategy == "weighted_sum_2" and pooling_strategy != "mean":
            raise ValueError(
                f"Invalid pooling strategy: {pooling_strategy} for layer weight strategy 'weighted_sum_2'. \
                    Choose 'mean' for weighted_sum_2, because it already returns [B,F] \
                        using mean over T dimension in each layer."
            )

        if pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

    def get_layer_weights(self):
        layer_weights = [w.detach().item() for w in self.layer_weights]
        layer_weights = F.softmax(torch.tensor(layer_weights), dim=0)
        return layer_weights

    def _weighted_sum(self, x: torch.Tensor) -> torch.Tensor:
        """
        Weighted sum over the layers dimension.
        Args:
            x: Input tensor of shape [B, NUM_LAYERS, SEQUENCE_LENGTH, FEATURE_DIM]
        Returns:
            Weighted sum tensor of shape [B, SEQUENCE_LENGTH, FEATURE_DIM]
        """

        B, NUM_LAYERS, SEQ_LEN, FEAT_DIM = x.shape

        layer_weights = torch.stack([w for w in self.layer_weights])
        layer_weights = F.softmax(layer_weights, dim=0)
        layer_weights = layer_weights.view(NUM_LAYERS, 1, 1)

        expanded_weights = layer_weights.expand(B, NUM_LAYERS, SEQ_LEN, FEAT_DIM)
        # Apply weights to the input
        weighted_layers = x * expanded_weights
        # Sum over the layers dimension
        # Shape: [B, SEQ_LEN, FEAT_DIM]
        weighted_sum = weighted_layers.sum(dim=1)

        return weighted_sum

    def _weighted_sum_2(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Weighted sum over the layers dimension with sequence mean.
        Args:
            x: Input tensor of shape [B, NUM_LAYERS, SEQUENCE_LENGTH, FEATURE_DIM]
            mask: Optional [B, SEQUENCE_LENGTH] padding mask (1 = valid)
        Returns:
            Weighted sum tensor of shape [B, SEQUENCE_LENGTH, FEATURE_DIM]
        """

        B, NUM_LAYERS, SEQ_LEN, FEAT_DIM = x.shape

        x = masked_mean(x, mask, dim=2)

        layer_weights = torch.stack([w for w in self.layer_weights])
        layer_weights = F.softmax(layer_weights, dim=0)
        layer_weights = layer_weights.view(1, NUM_LAYERS, 1)
        expanded_weights = layer_weights.expand(B, NUM_LAYERS, FEAT_DIM)
        # Apply weights to the input
        weighted_layers = x * expanded_weights
        # Sum over the layers dimension
        # Shape: [B, SEQ_LEN, FEAT_DIM]
        weighted_sum = weighted_layers.sum(dim=1)

        return weighted_sum

    def _specific_layer(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return x[:, layer_idx, :]

    @abstractmethod
    def _get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Method to get embeddings:
        For dynamic model: returns [B,num_layers+1,T,F]
        For embedding model: returns [B,num_feature_layers,F]
        """
        pass

    @abstractmethod
    def _get_embedding_dim(self) -> int:
        pass

    def _apply_layer_weighting(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        if self.layer_weight_strategy == "per_layer":
            embeddings = self._specific_layer(embeddings, self.specific_layer_idx) # [B,T,F]
        elif self.layer_weight_strategy == "weighted_sum":
            embeddings = self._weighted_sum(embeddings) # [B,T,F]
        elif self.layer_weight_strategy == "weighted_sum_2":
            embeddings = self._weighted_sum_2(embeddings, mask) # [B,F]
        elif self.layer_weight_strategy == "routing":
            embeddings = self.mol_gating(embeddings, mask)
        else:
            raise ValueError(f"Invalid layer weight strategy: {self.layer_weight_strategy}")

        return embeddings

    def _apply_pooling(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply pooling over the time dimension.
        embeddings: [B,T,F]
        mask: optional [B,T] padding mask (1 = valid), used by mean pooling
        """
        if self.pooling_strategy == "mean":
            # Mean pooling over the valid (non-padded) frames
            return masked_mean(embeddings, mask, dim=1)  # [B,F]

        elif self.pooling_strategy == "attpool":
            return self.attpool(embeddings, mask)
        else:
            raise ValueError(f"Invalid pooling strategy: {self.pooling_strategy}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get embeddings (subclasses may also return a [B,T] padding mask)
        outputs = self._get_embeddings(x)
        if isinstance(outputs, tuple) and len(outputs) == 3:
            embeddings, genders, mask = outputs
        else:
            embeddings, genders = outputs
            mask = None
        # Apply layer weighting
        embeddings = self._apply_layer_weighting(embeddings, mask)
        # weighted_sum_2 and routing already returns [B,F], so we skip pooling
        if self.layer_weight_strategy == "weighted_sum_2" or self.layer_weight_strategy == "routing":
            logits_input = embeddings
        else:
            # Apply pooling
            logits_input = self._apply_pooling(embeddings, mask)  # [B,F] for "mean" or [B,2F] for "attpool"
        if self.gender_encoder is not None:
            gender_emb = self.gender_encoder(genders)
            logits_input = torch.cat((logits_input, gender_emb), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SEREmbeddingModel(SERBaseModel):
    """
    Speech Emotion Recognition model that uses pre-extracted embeddings as input.
    This model expects pre-computed features instead of processing raw audio through a backbone.

    Input:
        x: Pre-extracted features tensor of shape [batch_size, num_feature_layers, sequence_length, feature_dim]

    The model supports different layer weighting strategies:
    - 'per_layer': Uses features from a specific layer
    - 'weighted_sum': Learns weights to combine features from all layers

    And different pooling strategies:
    - 'mean': Simple mean pooling over the sequence dimension
    - 'attpool': Attentive Statistics Pooling (only available with 'per_layer' strategy)
    """
    def __init__(
        self,
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        layer_weight_strategy: str = "per_layer",
        num_feature_layers: int = 25,
        specific_layer_idx: int = -1,
        pooling_strategy: str = "mean",
    ):
        super().__init__(
            mlp_input_dim=mlp_input_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_num_layers=mlp_num_layers,
            mlp_output_size=mlp_output_size,
            mlp_dropout=mlp_dropout,
            mlp_activation_func=mlp_activation_func,
            layer_weight_strategy=layer_weight_strategy,
            num_feature_layers=num_feature_layers,
            specific_layer_idx=specific_layer_idx,
            pooling_strategy=pooling_strategy,
        )

    def _get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simply returns the pre-extracted features.

        Args:
            x: Input tensor of shape [batch_size, num_feature_layers, sequence_length, feature_dim]
                These are pre-extracted features, unlike SERDynamicModel which processes raw input
                through a backbone.

        Returns:
            (features, genders, mask): the features unchanged, no gender information,
            and a [B, sequence_length] padding mask when EmbeddingCollate passes lengths
        """
        if isinstance(x, (tuple, list)):
            features, lengths = x
            return features, None, lengths_to_mask(lengths, features.shape[2])
        return x, None, None

    def _get_embedding_dim(self) -> int:
        """
        Returns the dimension of the input features, which is determined by the first layer
        of the MLP.

        Returns:
            int: The feature dimension
        """
        return self.mlp.layers[0].in_features


class SERLastLayerEmbeddingModel(nn.Module):
    """
    Model that uses the last layer of the embeddings model.

    It does not apply layer weighting strategies.
    """

    def __init__(
        self,
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        pooling_strategy: str = "mean", # "mean" or "attpool"
        use_swiglu_mlp: bool = False,
    ):
        super().__init__()
        self.pooling_strategy = pooling_strategy
        if pooling_strategy not in ["mean", "attpool"]:
            raise ValueError(
                f"Invalid pooling strategy: {pooling_strategy}. Choose 'mean' or 'attpool'."
            )

        if pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        if use_swiglu_mlp:
            print("Using SwishGLU MLP!!!!!!!!!!!")
            self.mlp = MLP_SwiGLU(
                input_size=mlp_input_dim,
                hidden_dim=mlp_hidden_dim,
                output_size=mlp_output_size,
                dropout=mlp_dropout,
            )
        else:
            # MLP
            self.mlp = MLPBase(
                input_size=mlp_input_dim,
                hidden_dim=mlp_hidden_dim,
                num_layers=mlp_num_layers,
                output_size=mlp_output_size,
                dropout=mlp_dropout,
                activation_func=mlp_activation_func,
            )

    def _apply_pooling(self, embeddings: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply pooling over the time dimension.
        embeddings: [B,T,F]
        mask: optional [B,T] padding mask (1 = valid), used by mean pooling
        """
        if self.pooling_strategy == "mean":
            # Mean pooling over the valid (non-padded) frames
            return masked_mean(embeddings, mask, dim=1)  # [B,F]

        elif self.pooling_strategy == "attpool":
            return self.attpool(embeddings, mask)
        else:
            raise ValueError(f"Invalid pooling strategy: {self.pooling_strategy}")

    def forward(self, x) -> torch.Tensor:
        # LastLayerEmbeddingCollate returns (embeddings, lengths); a bare tensor is still accepted
        if isinstance(x, (tuple, list)):
            embeddings, lengths = x
            mask = lengths_to_mask(lengths, embeddings.shape[1])
        else:
            embeddings, mask = x, None
        # Apply pooling
        logits_input = self._apply_pooling(embeddings, mask) # [B, F] or [B,2*F]
        # MLP classification
        logits = self.mlp(logits_input)
        return logits


class SERDynamicModel(SERBaseModel):
    """
    Uses a pretrained backbone (e.g. WavLM).
    """
    def __init__(
        self,
        model_name: str = "microsoft/wavlm-large",
        freeze_backbone: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
        self.backbone = AutoModel.from_pretrained(model_name, config=config)

        # Whisper is an encoder-encoder model, we only need the encoder part
        if "whisper" in model_name.lower():
            self.backbone = self.backbone.encoder

        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self._freeze_backbone()
            self.backbone.eval()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        modality_input, genders = x

        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone(**modality_input, output_hidden_states=True)
        else:
            outputs = self.backbone(**modality_input, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple of (layer_0,...,layer_n)
        # [num_layers,B,T,F]
        all_layers = torch.stack(hidden_states)
        # transform to [B,num_layers,T,F]
        all_layers = all_layers.permute(1, 0, 2, 3)
        # [B,T] padding mask for the hidden states (None if unavailable, e.g. Whisper)
        mask = get_frame_mask(self.backbone, modality_input, all_layers.shape[2])
        return all_layers, genders, mask

    def _get_embedding_dim(self) -> int:
        return self.mlp.layers[0].in_features


class XEUSModel(SERBaseModel):
    """
    Uses XEUS as backbone.
    """
    def __init__(
        self,
        checkpoint_path: str = "checkpoints/xeus_checkpoint.pth",
        freeze_backbone: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.backbone, _ = SSLTask.build_model_from_file(
            None,
            checkpoint_path,
        )

        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            self._freeze_backbone()
            self.backbone.eval()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, genders = x
        wavs = x["wavs"]
        wav_lengths = x["wav_lengths"]

        # Per-layer hidden states and their [B,T] padding mask
        hidden_states, mask = xeus_encode(self.backbone, wavs, wav_lengths, self.freeze_backbone)
        # [num_layers,B,T,F]
        all_layers = torch.stack(hidden_states)
        # transform to [B,num_layers,T,F]
        all_layers = all_layers.permute(1, 0, 2, 3)
        return all_layers, genders, mask

    def _get_embedding_dim(self) -> int:
        return self.mlp.layers[0].in_features


class NESTModel(SERBaseModel):
    """
    Uses NEST as backbone.
    """
    def __init__(
        self,
        model_name: str = "nvidia/ssl_en_nest_xlarge_v1.0",
        freeze_backbone: bool = True,
        **kwargs
    ):
        print("INSIDE NEST MODEL")
        super().__init__(**kwargs)
        nest_model = EncDecDenoiseMaskedTokenPredModel.from_pretrained(model_name=model_name)
        self.backbone = nest_model.encoder
        self.preprocessor = nest_model.preprocessor
        self.hidden_states = []

        # Register forward hooks for all encoder layers
        for layer in self.backbone.layers:
            layer.register_forward_hook(self._hook_fn)

        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            self._freeze_backbone()
            self.backbone.eval()

    def _hook_fn(self, module, input, output):
        """Hook function to capture layer outputs"""
        self.hidden_states.append(output)

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x, genders = x
        wavs = x["wavs"]
        wav_lengths = x["wav_lengths"]
        # Clear previous hidden states
        self.hidden_states = []

        if self.freeze_backbone:
            with torch.no_grad():
                # Extract Mel spectrograms
                processed_signal, processed_signal_length = self.preprocessor(input_signal=wavs, length=wav_lengths)
                # Hidden states will be captured by the forward hook
                _, encoded_lengths = self.backbone(audio_signal=processed_signal, length=processed_signal_length)
        else:
            # Extract Mel spectrograms
            processed_signal, processed_signal_length = self.preprocessor(input_signal=wavs, length=wav_lengths)
            # Hidden states will be captured by the forward hook
            _, encoded_lengths = self.backbone(audio_signal=processed_signal, length=processed_signal_length)
        # [num_layers,B,T,F]
        all_layers = torch.stack(self.hidden_states)
        # transform to [B,num_layers,T,F]
        all_layers = all_layers.permute(1, 0, 2, 3)
        # The encoder returns the number of valid frames per clip
        mask = lengths_to_mask(encoded_lengths.to(all_layers.device), all_layers.shape[2])
        return all_layers, genders, mask

    def _get_embedding_dim(self) -> int:
        return self.mlp.layers[0].in_features


class SERDynamicAudioTextModel(FrozenBackboneMixin, nn.Module):
    """
    Model that uses audio and text backbones to extract embeddings and combines them using an MLP.

    The model supports different layer weighting strategies:

    - 'per_layer': Uses features from a specific layer
    - 'weighted_sum': Learns weights to combine features from all layers

    And different pooling strategies:

    - 'mean': Simple mean pooling over the sequence dimension
    - 'attpool': Attentive Statistics Pooling (only available with 'per_layer' strategy)
    """
    def __init__(
        self,
        # audio
        audio_model_name: str = "microsoft/wavlm-large",
        freeze_audio_backbone: bool = True,
        audio_layer_weight_strategy: str = "per_layer",
        audio_num_feature_layers: int = 25,
        specific_audio_layer_idx: int = -1,
        audio_pooling_strategy: str = "mean",
        # text
        text_model_name: str = "intfloat/e5-large-v2",
        freeze_text_backbone: bool = True,
        text_layer_weight_strategy: str = "per_layer",
        text_num_feature_layers: int = 25,
        specific_text_layer_idx: int = -1,
        text_pooling_strategy: str = "mean",
        # gender information
        use_gender_emb: bool = False,
        gender_embedding_dim: int = 16,
        # mlp
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        # projection
        audio_feat_dim: int = 1024,
        text_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        text_proj_dropout: float = 0.2,
        # use transformer encoder
        use_transformer_enc: bool = False,
        # use attentive pooling after projection
        use_attpool_after_proj: bool = False,
        # Central Kernel Alignment
        use_cka_loss: bool = False,
    ):
        super().__init__()
        self.audio_model_name = audio_model_name
        self.text_model_name = text_model_name

        audio_config = AutoConfig.from_pretrained(audio_model_name, output_hidden_states=True)
        self.audio_backbone = AutoModel.from_pretrained(audio_model_name, config=audio_config)

        text_config = AutoConfig.from_pretrained(text_model_name, output_hidden_states=True)
        self.text_backbone = AutoModel.from_pretrained(text_model_name, config=text_config)

        self.gender_encoder = None
        if use_gender_emb:
            print("Using Gender Embedding!")
            self.gender_encoder = nn.Embedding(num_embeddings=2, embedding_dim=gender_embedding_dim)
            mlp_input_dim = mlp_input_dim + gender_embedding_dim

        # Whisper is an encoder-encoder model, we only need the encoder part
        if "whisper" in audio_model_name.lower():
            self.audio_backbone = self.audio_backbone.encoder

        self.freeze_audio_backbone = freeze_audio_backbone
        self.freeze_text_backbone = freeze_text_backbone
        if freeze_audio_backbone:
            self._freeze_backbone(self.audio_backbone)
            self.audio_backbone.eval()
        if freeze_text_backbone:
            self._freeze_backbone(self.text_backbone)
            self.text_backbone.eval()

        self.audio_layer_weight_strategy = audio_layer_weight_strategy
        self.text_layer_weight_strategy = text_layer_weight_strategy

        self.audio_pooling_strategy = audio_pooling_strategy
        self.text_pooling_strategy = text_pooling_strategy

        # Validate layer_weight_strategy
        if audio_layer_weight_strategy == "weighted_sum":
            self.audio_layer_weights = nn.ParameterList(
                [nn.Parameter(torch.zeros(1)) for _ in range(audio_num_feature_layers)]
            )
        elif audio_layer_weight_strategy == "per_layer":
            if specific_audio_layer_idx < 0:
                specific_audio_layer_idx = audio_num_feature_layers - 1
            self.specific_audio_layer_idx = specific_audio_layer_idx

        if text_layer_weight_strategy == "weighted_sum":
            # self.text_layer_weights = nn.ParameterList(
            #     [nn.Parameter(torch.zeros(1)) for _ in range(text_num_feature_layers)]
            # )
            self.text_layer_weights = nn.ParameterList(
                [nn.Parameter(torch.randn(1)) for _ in range(text_num_feature_layers)]
            )
        elif text_layer_weight_strategy == "per_layer":
            if specific_text_layer_idx < 0:
                specific_text_layer_idx = text_num_feature_layers - 1
            self.specific_text_layer_idx = specific_text_layer_idx

        if audio_pooling_strategy == "attpool" and audio_layer_weight_strategy == "per_layer":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.audio_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        elif text_pooling_strategy == "attpool" and text_layer_weight_strategy == "per_layer":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.text_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        # Audio Projection layer
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text Projection layer
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

        self.use_attpool_after_proj = use_attpool_after_proj

        self.cka_module = None
        if use_cka_loss:
            self.cka_module = CKALoss()

        self.use_transformer_enc = use_transformer_enc
        if use_transformer_enc:
            print("Using Transformer Encoder!")
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_feat_dim,
                nhead=1,
                dim_feedforward=audio_feat_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_feat_dim,
                nhead=1,
                dim_feedforward=text_feat_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

        # MLP
        self.mlp = MLPBase(
            input_size=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            num_layers=mlp_num_layers,
            output_size=mlp_output_size,
            dropout=mlp_dropout,
            activation_func=mlp_activation_func,
        )

    def _freeze_backbone(self, model):
        for param in model.parameters():
            param.requires_grad = False

    def _stack_embeddings(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """
        Stack hidden states of the audio and text backbones.
        Args:
            hidden_states: List of hidden states of the audio and text backbones
        Returns:
            Stacked hidden states of shape [B, num_layers, T, F]
        """
        all_layers = torch.stack(hidden_states)
        # transform to [B,num_layers,T,F]
        all_layers = all_layers.permute(1, 0, 2, 3)
        return all_layers

    def _get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        audio, text, genders = x
        if self.freeze_audio_backbone:
            with torch.no_grad():
                audio_outputs = self.audio_backbone(**audio, output_hidden_states=True)
        else:
            audio_outputs = self.audio_backbone(**audio, output_hidden_states=True)

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs.hidden_states)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        return audio_hidden_states, text_hidden_states, genders

    def _specific_layer(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return x[:, layer_idx, :]  # [B,T,F]

    def _weighted_sum(
        self,
        x: torch.Tensor,
        modality: str,
        mask: Optional[torch.Tensor] = None,
        keep_time: bool = False,
    ) -> torch.Tensor:
        """
        Weighted sum over the layers dimension.
        Args:
            x: Input tensor of shape [B, NUM_LAYERS, SEQUENCE_LENGTH, FEATURE_DIM]
            mask: Optional [B, SEQUENCE_LENGTH] padding mask (1 = valid)
            keep_time: If True, only combine the layers and return [B, SEQUENCE_LENGTH, FEATURE_DIM]
                (for sequence encoders such as the transformer path). If False, also average
                over time and return [B, FEATURE_DIM]. Both use the same learned layer weights.
        Returns:
            [B, FEATURE_DIM], or [B, SEQUENCE_LENGTH, FEATURE_DIM] with keep_time=True
        """

        B, NUM_LAYERS, SEQ_LEN, FEAT_DIM = x.shape
        if modality == "audio":
            layer_weights = torch.stack([w for w in self.audio_layer_weights])
        elif modality == "text":
            layer_weights = torch.stack([w for w in self.text_layer_weights])
        else:
            raise ValueError(f"Invalid modality: {modality}. Choose 'audio' or 'text'.")
        layer_weights = F.softmax(layer_weights, dim=0)
        if keep_time:
            # [NUM_LAYERS] -> [1, NUM_LAYERS, 1, 1]; sum over layers keeps the time axis
            return (x * layer_weights.view(1, NUM_LAYERS, 1, 1)).sum(dim=1)
        # take the mean of the hidden states over time (ignoring padding)
        x = masked_mean(x, mask, dim=2)
        layer_weights = layer_weights.view(1, NUM_LAYERS, 1)
        expanded_weights = layer_weights.expand(B, NUM_LAYERS, FEAT_DIM)
        # Apply weights to the input
        weighted_layers = x * expanded_weights
        # Sum over the layers dimension
        # Shape: [B, NUM_LAYERS, FEAT_DIM]
        weighted_sum = weighted_layers.sum(dim=1)
        # Shape: [B, FEAT_DIM]
        return weighted_sum

    def _get_padding_masks(
        self,
        x,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """[B,T] padding masks for the audio and text hidden states (None if unavailable)."""
        audio, text = x[0], x[1]
        audio_mask = get_frame_mask(self.audio_backbone, audio, audio_hidden_states.shape[2])
        text_mask = get_frame_mask(self.text_backbone, text, text_hidden_states.shape[2])
        return audio_mask, text_mask

    def _apply_pooling(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Audio Modality
        if self.audio_layer_weight_strategy == "per_layer":
            audio_embeddings = self._specific_layer(audio_hidden_states, self.specific_audio_layer_idx) # [B,T,F]
            # Attentive Statistics Pooling applied only to the per_layer strategy
            if self.audio_pooling_strategy == "attpool":
                audio_embeddings = self.audio_attpool(audio_embeddings, audio_mask)
            else:
                audio_embeddings = masked_mean(audio_embeddings, audio_mask, dim=1)

        elif self.audio_layer_weight_strategy == "weighted_sum":
            audio_embeddings = self._weighted_sum(audio_hidden_states, modality="audio", mask=audio_mask) # [B,F]

        # Text Modality
        if self.text_layer_weight_strategy == "per_layer":
            text_embeddings = self._specific_layer(text_hidden_states, self.specific_text_layer_idx)
            # Attentive Statistics Pooling applied only to the per_layer strategy
            if self.text_pooling_strategy == "attpool":
                text_embeddings = self.text_attpool(text_embeddings, text_mask)
            else:
                text_embeddings = masked_mean(text_embeddings, text_mask, dim=1)

        elif self.text_layer_weight_strategy == "weighted_sum":
            text_embeddings = self._weighted_sum(text_hidden_states, modality="text", mask=text_mask)

        return audio_embeddings, text_embeddings


    def apply_transformer_enc(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Audio Modality
        if self.audio_layer_weight_strategy == "per_layer":
            audio_hidden_states = self._specific_layer(audio_hidden_states, self.specific_audio_layer_idx) # [B,T,F]
            # Attentive Statistics Pooling applied only to the per_layer strategy
        elif self.audio_layer_weight_strategy == "weighted_sum":
            # Combine the layers but keep the time axis for the transformer
            audio_hidden_states = self._weighted_sum(audio_hidden_states, modality="audio", keep_time=True) # [B,T,F]

        # Text Modality
        if self.text_layer_weight_strategy == "per_layer":
            text_hidden_states = self._specific_layer(text_hidden_states, self.specific_text_layer_idx)
            # Attentive Statistics Pooling applied only to the per_layer strategy
        elif self.text_layer_weight_strategy == "weighted_sum":
            # Combine the layers but keep the time axis for the transformer
            text_hidden_states = self._weighted_sum(text_hidden_states, modality="text", keep_time=True) # [B,T,F]

        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)

        # Transformer Encoder (each sample attends only to its own valid frames/tokens)
        audio_hidden_states = self.audio_trans_enc(audio_hidden_states, src_key_padding_mask=key_padding_mask(audio_mask))
        text_hidden_states = self.text_trans_enc(text_hidden_states, src_key_padding_mask=key_padding_mask(text_mask))

        # Mean pooling over T
        audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)

        return audio_embeddings, text_embeddings


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get embeddings
        audio_hidden_states, text_hidden_states, genders = self._get_embeddings(x)
        # [B,T] padding masks (None when unavailable, e.g. Whisper)
        audio_mask, text_mask = self._get_padding_masks(x, audio_hidden_states, text_hidden_states)
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings = self.apply_transformer_enc(
                audio_hidden_states, text_hidden_states, audio_mask, text_mask
            )
        else:
            # Apply layer weighting (pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings = self._apply_pooling(
                audio_hidden_states, text_hidden_states, audio_mask, text_mask
            )
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)

            if self.use_attpool_after_proj:
                # use sigmoid to get weights for audio and text embeddings
                audio_embeddings_sw = torch.sigmoid(audio_embeddings)
                text_embeddings_sw = torch.sigmoid(text_embeddings)

                audio_embeddings = audio_embeddings * audio_embeddings_sw
                text_embeddings = text_embeddings * text_embeddings_sw

        # Gender embedding
        if self.gender_encoder is not None:
            gender_emb = self.gender_encoder(genders)
            logits_input = torch.cat((audio_embeddings, text_embeddings, gender_emb), dim=-1)  # [B,AF+TF]
        else:
            # Concatenate audio and text embeddings
            logits_input = torch.cat((audio_embeddings, text_embeddings), dim=-1)  # [B, AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)

        if self.cka_module is not None:
            cka_loss = self.cka_module(audio_embeddings, text_embeddings)
            return logits, cka_loss

        return logits


class SERXEUSModelTextModel(FrozenBackboneMixin, nn.Module):
    """
    Model that uses audio and text backbones to extract embeddings and combines them using an MLP.

    The model supports different layer weighting strategies:

    - 'per_layer': Uses features from a specific layer
    - 'weighted_sum': Learns weights to combine features from all layers

    And different pooling strategies:

    - 'mean': Simple mean pooling over the sequence dimension
    - 'attpool': Attentive Statistics Pooling (only available with 'per_layer' strategy)
    """
    def __init__(
        self,
        # audio
        audio_checkpoint_path: str = None,
        freeze_audio_backbone: bool = True,
        audio_layer_weight_strategy: str = "per_layer",
        audio_num_feature_layers: int = 25,
        specific_audio_layer_idx: int = -1,
        audio_pooling_strategy: str = "mean",
        # text
        text_model_name: str = "intfloat/e5-large-v2",
        freeze_text_backbone: bool = True,
        text_layer_weight_strategy: str = "per_layer",
        text_num_feature_layers: int = 25,
        specific_text_layer_idx: int = -1,
        text_pooling_strategy: str = "mean",
        # mlp
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        # projection
        audio_feat_dim: int = 1024,
        text_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        text_proj_dropout: float = 0.2,
    ):
        super().__init__()
        self.audio_backbone, _ = SSLTask.build_model_from_file(
            None,
            audio_checkpoint_path,
        )
        text_config = AutoConfig.from_pretrained(text_model_name, output_hidden_states=True)
        self.text_backbone = AutoModel.from_pretrained(text_model_name, config=text_config)

        self.freeze_audio_backbone = freeze_audio_backbone
        self.freeze_text_backbone = freeze_text_backbone
        if freeze_audio_backbone:
            self._freeze_backbone(self.audio_backbone)
            self.audio_backbone.eval()
        if freeze_text_backbone:
            self._freeze_backbone(self.text_backbone)
            self.text_backbone.eval()

        self.audio_layer_weight_strategy = audio_layer_weight_strategy
        self.text_layer_weight_strategy = text_layer_weight_strategy

        self.audio_pooling_strategy = audio_pooling_strategy
        self.text_pooling_strategy = text_pooling_strategy

        # Validate layer_weight_strategy
        if audio_layer_weight_strategy == "weighted_sum":
            self.audio_layer_weights = nn.ParameterList(
                [nn.Parameter(torch.zeros(1)) for _ in range(audio_num_feature_layers)]
            )
        elif audio_layer_weight_strategy == "per_layer":
            if specific_audio_layer_idx < 0:
                specific_audio_layer_idx = audio_num_feature_layers - 1
            self.specific_audio_layer_idx = specific_audio_layer_idx

        if text_layer_weight_strategy == "weighted_sum":
            # self.text_layer_weights = nn.ParameterList(
            #     [nn.Parameter(torch.zeros(1)) for _ in range(text_num_feature_layers)]
            # )
            self.text_layer_weights = nn.ParameterList(
                [nn.Parameter(torch.randn(1)) for _ in range(text_num_feature_layers)]
            )
        elif text_layer_weight_strategy == "per_layer":
            if specific_text_layer_idx < 0:
                specific_text_layer_idx = text_num_feature_layers - 1
            self.specific_text_layer_idx = specific_text_layer_idx

        if audio_pooling_strategy == "attpool" and audio_layer_weight_strategy == "per_layer":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.audio_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        elif text_pooling_strategy == "attpool" and text_layer_weight_strategy == "per_layer":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.text_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        # Audio Projection layer
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text Projection layer
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

        # MLP
        self.mlp = MLPBase(
            input_size=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            num_layers=mlp_num_layers,
            output_size=mlp_output_size,
            dropout=mlp_dropout,
            activation_func=mlp_activation_func,
        )

    def _freeze_backbone(self, model):
        for param in model.parameters():
            param.requires_grad = False

    def _stack_embeddings(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """
        Stack hidden states of the audio and text backbones.
        Args:
            hidden_states: List of hidden states of the audio and text backbones
        Returns:
            Stacked hidden states of shape [B, num_layers, T, F]
        """
        all_layers = torch.stack(hidden_states)
        # transform to [B,num_layers,T,F]
        all_layers = all_layers.permute(1, 0, 2, 3)
        return all_layers

    def _get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        audio, text = x
        wavs = audio["wavs"]
        wav_lengths = audio["wav_lengths"]

        # Per-layer hidden states and their [B,T] padding mask
        audio_outputs, audio_mask = xeus_encode(self.audio_backbone, wavs, wav_lengths, self.freeze_audio_backbone)
        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        return audio_hidden_states, text_hidden_states, audio_mask

    def _specific_layer(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return x[:, layer_idx, :]  # [B,T,F]

    def _weighted_sum(self, x: torch.Tensor, modality: str, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Weighted sum over the layers dimension.
        Args:
            x: Input tensor of shape [B, NUM_LAYERS, SEQUENCE_LENGTH, FEATURE_DIM]
            mask: Optional [B, SEQUENCE_LENGTH] padding mask (1 = valid)
        Returns:
            Weighted sum tensor of shape [B, SEQUENCE_LENGTH, FEATURE_DIM]
        """

        B, NUM_LAYERS, SEQ_LEN, FEAT_DIM = x.shape
        # take the mean of the hidden states over time (ignoring padding)
        x = masked_mean(x, mask, dim=2)
        if modality == "audio":
            layer_weights = torch.stack([w for w in self.audio_layer_weights])
        elif modality == "text":
            layer_weights = torch.stack([w for w in self.text_layer_weights])
        layer_weights = F.softmax(layer_weights, dim=0)
        layer_weights = layer_weights.view(1, NUM_LAYERS, 1)
        expanded_weights = layer_weights.expand(B, NUM_LAYERS, FEAT_DIM)
        # Apply weights to the input
        weighted_layers = x * expanded_weights
        # Sum over the layers dimension
        # Shape: [B, NUM_LAYERS, FEAT_DIM]
        weighted_sum = weighted_layers.sum(dim=1)
        # Shape: [B, FEAT_DIM]
        return weighted_sum

    def _apply_pooling(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Audio Modality
        if self.audio_layer_weight_strategy == "per_layer":
            audio_embeddings = self._specific_layer(audio_hidden_states, self.specific_audio_layer_idx) # [B,T,F]
            # Attentive Statistics Pooling applied only to the per_layer strategy
            if self.audio_pooling_strategy == "attpool":
                audio_embeddings = self.audio_attpool(audio_embeddings, audio_mask)
            else:
                audio_embeddings = masked_mean(audio_embeddings, audio_mask, dim=1)

        elif self.audio_layer_weight_strategy == "weighted_sum":
            audio_embeddings = self._weighted_sum(audio_hidden_states, modality="audio", mask=audio_mask) # [B,F]

        # Text Modality
        if self.text_layer_weight_strategy == "per_layer":
            text_embeddings = self._specific_layer(text_hidden_states, self.specific_text_layer_idx)
            # Attentive Statistics Pooling applied only to the per_layer strategy
            if self.text_pooling_strategy == "attpool":
                text_embeddings = self.text_attpool(text_embeddings, text_mask)
            else:
                text_embeddings = masked_mean(text_embeddings, text_mask, dim=1)

        elif self.text_layer_weight_strategy == "weighted_sum":
            text_embeddings = self._weighted_sum(text_hidden_states, modality="text", mask=text_mask)

        return audio_embeddings, text_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get embeddings
        audio_hidden_states, text_hidden_states, audio_mask = self._get_embeddings(x)
        # Pool over time, ignoring padded frames/tokens
        text_mask = get_frame_mask(self.text_backbone, x[1], text_hidden_states.shape[2])
        audio_embeddings, text_embeddings = self._apply_pooling(
            audio_hidden_states, text_hidden_states, audio_mask, text_mask
        )
        # Audio projection
        audio_embeddings = self.audio_proj(audio_embeddings)
        # Text projection
        text_embeddings = self.text_proj(text_embeddings)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERDynamicAudioTextModelSpeakerEmb(SERDynamicAudioTextModel):
    def __init__(
        self,
        # projection
        speaker_emb_dim: int = 512,
        speaker_emb_projection_dim: int = 1024,
        audio_feat_dim: int = 1024,
        text_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        text_proj_dropout: float = 0.2,
        speaker_emb_dropout: float = 0.2,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.speaker_emb_dim = speaker_emb_dim

        # Speaker embedding
        self.speaker_emb_proj = nn.Sequential(
            nn.Linear(speaker_emb_dim, speaker_emb_projection_dim),
            nn.ReLU(),
            nn.Dropout(speaker_emb_dropout),
        )

        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio, text, speaker_emb, genders = x
        # DynamicAudioTextSpeakerEmbCollate adds raw "wavs" for Whisper; the backbone doesn't take them
        audio_inputs = {k: v for k, v in audio.items() if k != "wavs"}
        if self.freeze_audio_backbone:
            with torch.no_grad():
                audio_outputs = self.audio_backbone(**audio_inputs, output_hidden_states=True)
        else:
            audio_outputs = self.audio_backbone(**audio_inputs, output_hidden_states=True)

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs.hidden_states)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        return audio_hidden_states, text_hidden_states, speaker_emb, genders

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, speaker_emb, genders = self._get_embeddings(x)
        # Apply layer weighting (pooling ignores padded frames/tokens)
        audio_mask, text_mask = self._get_padding_masks(x, audio_hidden_states, text_hidden_states)
        audio_embeddings, text_embeddings = self._apply_pooling(
            audio_hidden_states, text_hidden_states, audio_mask, text_mask
        )
        # Audio projection
        audio_embeddings = self.audio_proj(audio_embeddings)
        # Text projection
        text_embeddings = self.text_proj(text_embeddings)
        # Speaker embedding projection
        speaker_emb = self.speaker_emb_proj(speaker_emb)
        # Concatenate audio and text embeddings
        # Gender embedding
        if self.gender_encoder is not None:
            gender_emb = self.gender_encoder(genders)
            logits_input = torch.cat((audio_embeddings, text_embeddings, speaker_emb, gender_emb), dim=-1)  # [B,AF+TF]
        else:
            # Concatenate audio and text embeddings
            logits_input = torch.cat((audio_embeddings, text_embeddings, speaker_emb), dim=-1)  # [B, AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERXEUSTextModelSpeakerEmb(SERXEUSModelTextModel):
    def __init__(
        self,
        # projection
        speaker_emb_dim: int = 512,
        speaker_emb_projection_dim: int = 1024,
        audio_feat_dim: int = 1024,
        text_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        text_proj_dropout: float = 0.2,
        speaker_emb_dropout: float = 0.2,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.speaker_emb_dim = speaker_emb_dim

        # Speaker embedding
        self.speaker_emb_proj = nn.Sequential(
            nn.Linear(speaker_emb_dim, speaker_emb_projection_dim),
            nn.ReLU(),
            nn.Dropout(speaker_emb_dropout),
        )

        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio, text, speaker_emb = x
        wavs = audio["wavs"]
        wav_lengths = audio["wav_lengths"]

        # Per-layer hidden states and their [B,T] padding mask
        audio_outputs, audio_mask = xeus_encode(self.audio_backbone, wavs, wav_lengths, self.freeze_audio_backbone)

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        return audio_hidden_states, text_hidden_states, speaker_emb, audio_mask

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, speaker_emb, audio_mask = self._get_embeddings(x)
        # Pool over time, ignoring padded frames/tokens
        text_mask = get_frame_mask(self.text_backbone, x[1], text_hidden_states.shape[2])
        audio_embeddings, text_embeddings = self._apply_pooling(
            audio_hidden_states, text_hidden_states, audio_mask, text_mask
        )
        # Audio projection
        audio_embeddings = self.audio_proj(audio_embeddings)
        # Text projection
        text_embeddings = self.text_proj(text_embeddings)
        # Speaker embedding projection
        speaker_emb = self.speaker_emb_proj(speaker_emb)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, speaker_emb), dim=-1)
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERDynamicAudioTextModelSpeakerEmbMelSpec(SERDynamicAudioTextModel):
    def __init__(
        self,
        # Speaker emb projection
        speaker_emb_dim: int = 512,
        speaker_emb_projection_dim: int = 1024,
        # Audio projection
        audio_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        # Text projection
        text_feat_dim: int = 1024,
        text_proj_dropout: float = 0.2,
        speaker_emb_dropout: float = 0.2,
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.2,
        mel_spec_encoder_freeze_backbone: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.speaker_emb_dim = speaker_emb_dim

        # Speaker embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

        # Speaker embedding
        self.speaker_emb_proj = nn.Sequential(
            nn.Linear(speaker_emb_dim, speaker_emb_projection_dim),
            nn.ReLU(),
            nn.Dropout(speaker_emb_dropout),
        )

        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wavs_flag = False
        # DynamicAudioTextSpeakerEmbCollate returns (audio, text, speaker_emb, genders)
        audio, text, speaker_emb = x[0], x[1], x[2]
        # Remove "wavs" in case the model is Whisper
        if "wavs" in audio:
            wavs = audio.pop("wavs")
            wavs_flag = True
        if self.freeze_audio_backbone:
            with torch.no_grad():
                audio_outputs = self.audio_backbone(**audio, output_hidden_states=True)
        else:
            audio_outputs = self.audio_backbone(**audio, output_hidden_states=True)

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs.hidden_states)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        if wavs_flag:
            audio["wavs"] = wavs

        return audio_hidden_states, text_hidden_states, speaker_emb

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio = x[0]
        # Waveform lengths from the processor's sample-level attention_mask (if any)
        attention_mask = get_attention_mask(audio)
        if "wavs" in audio:
            audio = audio["wavs"]
        # "input_features" is specific for whisper
        elif "input_features" in audio:
            audio = audio["input_features"]
        else:
            audio = audio["input_values"]
        wav_lengths = None
        if attention_mask is not None and audio.dim() == 2 and attention_mask.shape[-1] == audio.shape[-1]:
            wav_lengths = attention_mask.long().sum(dim=-1)
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, speaker_emb = self._get_embeddings(x)
        # Apply layer weighting (pooling ignores padded frames/tokens)
        audio_mask, text_mask = self._get_padding_masks(x, audio_hidden_states, text_hidden_states)
        audio_embeddings, text_embeddings = self._apply_pooling(
            audio_hidden_states, text_hidden_states, audio_mask, text_mask
        )
        # Audio projection
        audio_embeddings = self.audio_proj(audio_embeddings)
        # Text projection
        text_embeddings = self.text_proj(text_embeddings)
        # Speaker embedding projection
        speaker_emb = self.speaker_emb_proj(speaker_emb)
        # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, speaker_emb, mel_spec_embeddings), dim=-1)
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERXEUSTextModelSpeakerEmbMelSpec(SERXEUSModelTextModel):
    def __init__(
        self,
        # Speaker emb projection
        speaker_emb_dim: int = 512,
        speaker_emb_projection_dim: int = 1024,
        # Audio projection
        audio_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        # Text projection
        text_feat_dim: int = 1024,
        text_proj_dropout: float = 0.2,
        speaker_emb_dropout: float = 0.2,
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.2,
        mel_spec_encoder_freeze_backbone: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.speaker_emb_dim = speaker_emb_dim

        # Speaker embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

        # Speaker embedding
        self.speaker_emb_proj = nn.Sequential(
            nn.Linear(speaker_emb_dim, speaker_emb_projection_dim),
            nn.ReLU(),
            nn.Dropout(speaker_emb_dropout),
        )

        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wavs_flag = False
        audio, text, speaker_emb = x
        wavs = audio["wavs"]
        wav_lengths = audio["wav_lengths"]
        # Remove "wavs" in case the model is Whisper
        if "wavs" in audio:
            wavs = audio.pop("wavs")
            wavs_flag = True
        # Per-layer hidden states and their [B,T] padding mask
        audio_outputs, audio_mask = xeus_encode(self.audio_backbone, wavs, wav_lengths, self.freeze_audio_backbone)

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        if wavs_flag:
            audio["wavs"] = wavs

        return audio_hidden_states, text_hidden_states, speaker_emb, audio_mask

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio, _, _ = x
        # XEUSNestTextSpeakerEmbCollate provides raw waveforms and their lengths
        wav_lengths = audio.get("wav_lengths") if "wavs" in audio else None
        if "wavs" in audio:
            audio = audio["wavs"]
        # "input_features" is specific for whisper
        elif "input_features" in audio:
            audio = audio["input_features"]
        else:
            audio = audio["input_values"]
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, speaker_emb, audio_mask = self._get_embeddings(x)
        # Pool over time, ignoring padded frames/tokens
        text_mask = get_frame_mask(self.text_backbone, x[1], text_hidden_states.shape[2])
        audio_embeddings, text_embeddings = self._apply_pooling(
            audio_hidden_states, text_hidden_states, audio_mask, text_mask
        )
        # Audio projection
        audio_embeddings = self.audio_proj(audio_embeddings)
        # Text projection
        text_embeddings = self.text_proj(text_embeddings)
        # Speaker embedding projection
        speaker_emb = self.speaker_emb_proj(speaker_emb)
        # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, speaker_emb, mel_spec_embeddings), dim=-1)
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERDynamicAudioTextMelSpecModel(SERDynamicAudioTextModel):
    def __init__(
        self,
        # Audio projection
        audio_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        # Text projection
        text_feat_dim: int = 1024,
        text_proj_dropout: float = 0.2,
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.2,
        mel_spec_encoder_freeze_backbone: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        # MelSpec embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wavs_flag = False
        audio, text, genders = x
        # Remove "wavs" in case the model is Whisper
        if "wavs" in audio:
            wavs = audio.pop("wavs")
            wavs_flag = True
        if self.freeze_audio_backbone:
            with torch.no_grad():
                audio_outputs = self.audio_backbone(**audio, output_hidden_states=True)
        else:
            audio_outputs = self.audio_backbone(**audio, output_hidden_states=True)

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)
        audio_hidden_states = self._stack_embeddings(audio_outputs.hidden_states)
        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        if wavs_flag:
            audio["wavs"] = wavs

        return audio_hidden_states, text_hidden_states, genders

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio, _, _ = x
        # Waveform lengths from the processor's sample-level attention_mask (if any)
        attention_mask = get_attention_mask(audio)
        if "wavs" in audio:
            audio = audio["wavs"]
        # "input_features" is specific for whisper
        elif "input_features" in audio:
            audio = audio["input_features"]
        else:
            audio = audio["input_values"]
        wav_lengths = None
        if attention_mask is not None and audio.dim() == 2 and attention_mask.shape[-1] == audio.shape[-1]:
            wav_lengths = attention_mask.long().sum(dim=-1)
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, genders = self._get_embeddings(x)
        # [B,T] padding masks (None when unavailable)
        audio_mask, text_mask = self._get_padding_masks(x, audio_hidden_states, text_hidden_states)
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings = self.apply_transformer_enc(
                audio_hidden_states, text_hidden_states, audio_mask, text_mask
            )
        else:
            # Apply layer weighting (pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings = self._apply_pooling(
                audio_hidden_states, text_hidden_states, audio_mask, text_mask
            )
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
        # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concatenate audio and text embeddings
        if self.gender_encoder is not None:
            gender_emb = self.gender_encoder(genders)
            logits_input = torch.cat((audio_embeddings, text_embeddings, mel_spec_embeddings, gender_emb), dim=-1)  # [B,AF+TF]
        else:
            # Concatenate audio and text embeddings
            logits_input = torch.cat((audio_embeddings, text_embeddings, mel_spec_embeddings), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERLastLayerEmbeddingTextModel(FrozenBackboneMixin, nn.Module):
    """
    Model that uses the last layer of the embeddings model.

    It does not apply layer weighting strategies.
    """

    def __init__(
        self,
        audio_pooling_strategy: str = "mean",
        # text
        text_model_name: str = "intfloat/e5-large-v2",
        freeze_text_backbone: bool = True,
        text_layer_weight_strategy: str = "per_layer",
        text_num_feature_layers: int = 25,
        specific_text_layer_idx: int = -1,
        text_pooling_strategy: str = "mean",
        # gender information
        use_gender_emb: bool = False,
        gender_embedding_dim: int = 16,
        # mlp
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        # projection
        audio_feat_dim: int = 1024,
        text_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        text_proj_dropout: float = 0.2,
        # use transformer encoder
        use_transformer_enc: bool = False,
        # use bi-lstm cross-attention pooling
        use_bi_lstm_cross_attn: bool = False,
    ):
        super().__init__()
        text_config = AutoConfig.from_pretrained(text_model_name, output_hidden_states=True)
        self.text_backbone = AutoModel.from_pretrained(text_model_name, config=text_config)

        self.gender_encoder = None
        if use_gender_emb:
            print("Using Gender Embedding!")
            self.gender_encoder = nn.Embedding(num_embeddings=2, embedding_dim=gender_embedding_dim)
            mlp_input_dim = mlp_input_dim + gender_embedding_dim

        self.freeze_text_backbone = freeze_text_backbone
        if freeze_text_backbone:
            self._freeze_backbone(self.text_backbone)
            self.text_backbone.eval()

        self.text_layer_weight_strategy = text_layer_weight_strategy

        self.audio_pooling_strategy = audio_pooling_strategy
        self.text_pooling_strategy = text_pooling_strategy

        # Validate layer_weight_strategy
        if text_layer_weight_strategy == "weighted_sum":
            self.text_layer_weights = nn.ParameterList(
                [nn.Parameter(torch.randn(1)) for _ in range(text_num_feature_layers)]
            )
        elif text_layer_weight_strategy == "per_layer":
            if specific_text_layer_idx < 0:
                specific_text_layer_idx = text_num_feature_layers - 1
            self.specific_text_layer_idx = specific_text_layer_idx

        if audio_pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.audio_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        elif text_pooling_strategy == "attpool" and text_layer_weight_strategy == "per_layer":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.text_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))


        # Audio Projection layer
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text Projection layer
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

        self.use_transformer_enc = use_transformer_enc
        if use_transformer_enc:
            print("Using Transformer Encoder!")
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_feat_dim,
                nhead=1,
                dim_feedforward=audio_feat_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_feat_dim,
                nhead=1,
                dim_feedforward=text_feat_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

        self.use_bi_lstm_cross_attn = use_bi_lstm_cross_attn
        if use_bi_lstm_cross_attn:
            print("Using Bi-LSTM Cross Attention!")
            self.audio_bi_lstm = nn.LSTM(
                input_size=audio_feat_dim,
                hidden_size=audio_feat_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.text_bi_lstm = nn.LSTM(
                input_size=text_feat_dim,
                hidden_size=text_feat_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.audio_attn = nn.MultiheadAttention(
                embed_dim=audio_feat_dim*2,
                num_heads=8,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.text_attn = nn.MultiheadAttention(
                embed_dim=text_feat_dim*2,
                num_heads=8,
                dropout=text_proj_dropout,
                batch_first=True,
            )

        # MLP
        self.mlp = MLPBase(
            input_size=mlp_input_dim,
            hidden_dim=mlp_hidden_dim,
            num_layers=mlp_num_layers,
            output_size=mlp_output_size,
            dropout=mlp_dropout,
            activation_func=mlp_activation_func,
        )

    # Position of the audio-embedding lengths in the LastLayerEmbeddingTextCollate output
    _audio_lengths_idx = 3

    def _freeze_backbone(self, model):
        for param in model.parameters():
            param.requires_grad = False

    def _stack_embeddings(self, hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """
        Stack hidden states of the audio and text backbones.
        Args:
            hidden_states: List of hidden states of the audio and text backbones
        Returns:
            Stacked hidden states of shape [B, num_layers, T, F]
        """
        all_layers = torch.stack(hidden_states)
        # transform to [B,num_layers,T,F]
        all_layers = all_layers.permute(1, 0, 2, 3)
        return all_layers

    def _get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        audio_hidden_states, text, genders = x[0], x[1], x[2]

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)

        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        return audio_hidden_states, text_hidden_states, genders

    def _specific_layer(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        return x[:, layer_idx, :]  # [B,T,F]

    def _weighted_sum(
        self,
        x: torch.Tensor,
        modality: str = "text",
        mask: Optional[torch.Tensor] = None,
        keep_time: bool = False,
    ) -> torch.Tensor:
        """
        Weighted sum over the layers dimension (only the text backbone has layers here).
        Args:
            x: Input tensor of shape [B, NUM_LAYERS, SEQUENCE_LENGTH, FEATURE_DIM]
            modality: kept for API compatibility with the other models; must be "text"
            mask: Optional [B, SEQUENCE_LENGTH] padding mask (1 = valid)
            keep_time: If True, only combine the layers and return [B, SEQUENCE_LENGTH, FEATURE_DIM]
                (for the transformer / BiLSTM paths). If False, also average over time and
                return [B, FEATURE_DIM]. Both use the same learned layer weights.
        Returns:
            [B, FEATURE_DIM], or [B, SEQUENCE_LENGTH, FEATURE_DIM] with keep_time=True
        """

        B, NUM_LAYERS, SEQ_LEN, FEAT_DIM = x.shape
        layer_weights = torch.stack([w for w in self.text_layer_weights])
        layer_weights = F.softmax(layer_weights, dim=0)
        if keep_time:
            # [NUM_LAYERS] -> [1, NUM_LAYERS, 1, 1]; sum over layers keeps the time axis
            return (x * layer_weights.view(1, NUM_LAYERS, 1, 1)).sum(dim=1)
        # take the mean of the hidden states over time (ignoring padding)
        x = masked_mean(x, mask, dim=2)
        layer_weights = layer_weights.view(1, NUM_LAYERS, 1)
        expanded_weights = layer_weights.expand(B, NUM_LAYERS, FEAT_DIM)
        # Apply weights to the input
        weighted_layers = x * expanded_weights
        # Sum over the layers dimension
        # Shape: [B, NUM_LAYERS, FEAT_DIM]
        weighted_sum = weighted_layers.sum(dim=1)
        # Shape: [B, FEAT_DIM]
        return weighted_sum

    def _get_padding_masks(
        self,
        x,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        [B,T] padding masks for the pre-extracted audio embeddings and the text tokens.
        The audio-embedding lengths sit at index `_audio_lengths_idx` of the collate output.
        """
        audio_mask = None
        if len(x) > self._audio_lengths_idx:
            audio_mask = lengths_to_mask(x[self._audio_lengths_idx], audio_hidden_states.shape[1])
        text_mask = get_frame_mask(self.text_backbone, x[1], text_hidden_states.shape[2])
        return audio_mask, text_mask

    def _apply_pooling(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Audio Modality
        if self.audio_pooling_strategy == "attpool":
            audio_embeddings = self.audio_attpool(audio_hidden_states, audio_mask)
        else:
            audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)

        # Text Modality
        if self.text_layer_weight_strategy == "per_layer":
            text_embeddings = self._specific_layer(text_hidden_states, self.specific_text_layer_idx)
            # Attentive Statistics Pooling applied only to the per_layer strategy
            if self.text_pooling_strategy == "attpool":
                text_embeddings = self.text_attpool(text_embeddings, text_mask)
            else:
                text_embeddings = masked_mean(text_embeddings, text_mask, dim=1)

        elif self.text_layer_weight_strategy == "weighted_sum":
            text_embeddings = self._weighted_sum(text_hidden_states, mask=text_mask)

        return audio_embeddings, text_embeddings


    def apply_transformer_enc(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Text Modality
        if self.text_layer_weight_strategy == "per_layer":
            text_hidden_states = self._specific_layer(text_hidden_states, self.specific_text_layer_idx)
            # Attentive Statistics Pooling applied only to the per_layer strategy
        elif self.text_layer_weight_strategy == "weighted_sum":
            # Combine the layers but keep the time axis for the sequence encoder
            text_hidden_states = self._weighted_sum(text_hidden_states, modality="text", keep_time=True) # [B,T,F]

        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)

        # Transformer Encoder (padded positions are excluded from attention)
        audio_hidden_states = self.audio_trans_enc(audio_hidden_states, src_key_padding_mask=key_padding_mask(audio_mask))
        text_hidden_states = self.text_trans_enc(text_hidden_states, src_key_padding_mask=key_padding_mask(text_mask))

        # Mean pooling over the valid frames/tokens
        audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)

        return audio_embeddings, text_embeddings


    def apply_bi_lstm_cross_attn(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Text Modality
        if self.text_layer_weight_strategy == "per_layer":
            text_hidden_states = self._specific_layer(text_hidden_states, self.specific_text_layer_idx)
            # Attentive Statistics Pooling applied only to the per_layer strategy
        elif self.text_layer_weight_strategy == "weighted_sum":
            # Combine the layers but keep the time axis for the sequence encoder
            text_hidden_states = self._weighted_sum(text_hidden_states, modality="text", keep_time=True) # [B,T,F]

        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)

        # Bi-LSTM (packed, so padding doesn't run through the recurrence)
        audio_hidden_states = run_rnn(self.audio_bi_lstm, audio_hidden_states, audio_mask)
        text_hidden_states = run_rnn(self.text_bi_lstm, text_hidden_states, text_mask)

        # Multihead Attention (padded keys are ignored)
        audio_hidden_states, _ = self.audio_attn(
            audio_hidden_states, text_hidden_states, text_hidden_states,
            key_padding_mask=key_padding_mask(text_mask),
        )
        text_hidden_states, _ = self.text_attn(
            text_hidden_states, audio_hidden_states, audio_hidden_states,
            key_padding_mask=key_padding_mask(audio_mask),
        )

        # Mean pooling over the valid frames/tokens
        audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)

        return audio_embeddings, text_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get embeddings
        audio_hidden_states, text_hidden_states, genders = self._get_embeddings(x)
        # [B,T] padding masks
        audio_mask, text_mask = self._get_padding_masks(x, audio_hidden_states, text_hidden_states)
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        else:
            # Apply layer weighting (pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings = self._apply_pooling(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
        # Gender embedding
        if self.gender_encoder is not None:
            gender_emb = self.gender_encoder(genders)
            logits_input = torch.cat((audio_embeddings, text_embeddings, gender_emb), dim=-1)  # [B,AF+TF]
        else:
            # Concatenate audio and text embeddings
            logits_input = torch.cat((audio_embeddings, text_embeddings), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERLastLayerEmbeddingTextMelSpecModel(SERLastLayerEmbeddingTextModel):
    def __init__(
        self,
        # Audio projection
        audio_feat_dim: int = 1024,
        audio_proj_dropout: float = 0.2,
        # Text projection
        text_feat_dim: int = 1024,
        text_proj_dropout: float = 0.2,
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.2,
        mel_spec_encoder_freeze_backbone: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        # Audio projection
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_feat_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text projection
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_feat_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

        # MelSpec embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

    # LastLayerEmbeddingTextMelSpecCollate returns (features, text, genders, wavs, feature_lengths, wav_lengths)
    _audio_lengths_idx = 4

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text, genders, audio = x[0], x[1], x[2], x[3]
        if self.freeze_text_backbone:
            with torch.no_grad():
                text_outputs = self.text_backbone(**text, output_hidden_states=True)
        else:
            text_outputs = self.text_backbone(**text, output_hidden_states=True)

        text_hidden_states = self._stack_embeddings(text_outputs.hidden_states)

        return audio_hidden_states, text_hidden_states, genders, audio

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio = x[3]
        wav_lengths = x[5] if len(x) > 5 else None
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, genders, _ = self._get_embeddings(x)
        # [B,T] padding masks
        audio_mask, text_mask = self._get_padding_masks(x, audio_hidden_states, text_hidden_states)
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        else:
            # Apply layer weighting (pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings = self._apply_pooling(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
        # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concat Features
        if self.gender_encoder is not None:
            # Gender embedding
            gender_emb = self.gender_encoder(genders)
            logits_input = torch.cat((audio_embeddings, text_embeddings, mel_spec_embeddings, gender_emb), dim=-1)  # [B,AF+TF]
        else:
            # Concatenate audio and text embeddings
            logits_input = torch.cat((audio_embeddings, text_embeddings, mel_spec_embeddings), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class GraphAttentionLayer(nn.Module):
    """
    A simple single-head Graph Attention layer,
    treating each time-step as a node in a fully-connected “graph.”
    For a multi-head version, simply wrap multiple layers or use nn.MultiheadAttention.
    """
    def __init__(self, in_features, out_features, alpha=0.2):
        super().__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Linear(2*out_features, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B, T, F]; mask: optional [B, T] padding mask (1 = valid)
        B, T, F = x.shape
        # Transform
        h = self.W(x)  # [B, T, out_features]

        # Compute pairwise attentions
        # Expand to shape [B, T, T, out_features]
        h_i = h.unsqueeze(2).expand(-1, -1, T, -1)
        h_j = h.unsqueeze(1).expand(-1, T, -1, -1)
        # Concatenate along last dim
        a_input = torch.cat([h_i, h_j], dim=-1)  # [B, T, T, 2*out_features]

        # Score
        e = self.leakyrelu(self.a(a_input)).squeeze(-1)  # [B, T, T]

        # Softmax over j dimension (padded nodes j get zero weight)
        alpha = masked_softmax(e, mask, dim=-1)
        # Weighted sum
        # shape of alpha: [B, T, T], shape of h: [B, T, out_features]
        out = torch.bmm(alpha, h)  # [B, T, out_features]
        return out


class CoAttentionLayer(nn.Module):
    """
    A simple co-attention layer that aligns audio/text by computing
    cross-attention weights between them, then producing attended features.
    """
    def __init__(self, d_model):
        super().__init__()
        # Project to a common dimension
        self.proj_audio = nn.Linear(d_model, d_model, bias=False)
        self.proj_text  = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        xA: torch.Tensor,
        xT: torch.Tensor,
        maskA: Optional[torch.Tensor] = None,
        maskT: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        xA: [B, T_a, F]
        xT: [B, T_t, F]
        maskA / maskT: optional [B, T_a] / [B, T_t] padding masks (1 = valid)
        Returns: co-attended vectors for audio and text
        """
        # Project each
        A = self.proj_audio(xA)  # [B, T_a, F]
        T = self.proj_text(xT)   # [B, T_t, F]

        # Compute attention matrix
        # [B, T_a, T_t]
        affinity = torch.bmm(A, T.transpose(1, 2))

        # Softmax over T_t dimension for audio context,
        # and over T_a dimension for text context
        # (padded keys get zero weight)
        alpha_a = masked_softmax(affinity, maskT, dim=-1)                 # [B, T_a, T_t]
        alpha_t = masked_softmax(affinity.transpose(1, 2), maskA, dim=-1)  # [B, T_t, T_a]

        # Weighted sums -> co-attended representations
        # multiply original xA, xT, not the projected A/T
        coA = torch.bmm(alpha_a, xT)   # [B, T_a, F]
        coT = torch.bmm(alpha_t, xA)   # [B, T_t, F]

        return coA, coT



class SERBimodalEmbeddingModel(nn.Module):
    """
    Model that uses the last layer of the embeddings model.

    It does not apply layer weighting strategies.
    """

    def __init__(
        self,
        audio_pooling_strategy: str = "mean",
        # text
        text_pooling_strategy: str = "mean",
        # mlp
        mlp_input_dim: int = 768,
        mlp_hidden_dim: int = 1024,
        mlp_num_layers: int = 2,
        mlp_output_size: int = 7,
        mlp_dropout: float = 0.1,
        mlp_activation_func: str = "relu",
        # Audio projection
        audio_feat_dim: int = 1024,
        audio_proj_dim: int = 512,
        audio_proj_dropout: float = 0.2,
        # Text projection
        text_feat_dim: int = 1024,
        text_proj_dim: int = 512,
        text_proj_dropout: float = 0.2,
        # use transformer encoder
        use_transformer_enc: bool = False,
        # use bi-lstm cross-attention pooling
        use_bi_lstm_cross_attn: bool = False,
        # use hierarchical cross-attention model
        use_hcam: bool = False,
        # use MDAT
        use_mdat: bool = False,
        # use Multi-Head Attention MDAT
        use_mdat_multihead: bool = False,
        # use SwiGLU MLP
        use_swiglu_mlp: bool = False,
        # use attentive pooling after projection
        use_attpool_after_proj: bool = False,
        # Central Kernel Alignment
        use_cka_loss: bool = False,
    ):
        super().__init__()
        # Only one special pooling/fusion can be active at once.
        active_fusions = sum([use_transformer_enc, use_bi_lstm_cross_attn, use_hcam, use_mdat])
        if active_fusions > 1:
            raise ValueError(
                "Only one of {transformer, bi‐lstm cross‐attn, HCAM, MDAT} can be True."
            )

        self.audio_pooling_strategy = audio_pooling_strategy
        self.text_pooling_strategy = text_pooling_strategy

        if audio_pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.audio_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        elif text_pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.text_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))


        # Audio Projection layer
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_proj_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text Projection layer
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_proj_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

        self.use_attpool_after_proj = use_attpool_after_proj

        self.cka_module = None
        if use_cka_loss:
            self.cka_module = CKALoss()

        self.use_transformer_enc = use_transformer_enc
        if use_transformer_enc:
            print("Using Transformer Encoder!")
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_proj_dim,
                nhead=1,
                dim_feedforward=audio_proj_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_proj_dim,
                nhead=1,
                dim_feedforward=text_proj_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

        self.use_bi_lstm_cross_attn = use_bi_lstm_cross_attn
        if use_bi_lstm_cross_attn:
            print("Using Bi-LSTM Cross Attention!")
            self.audio_bi_lstm = nn.GRU(
                input_size=audio_proj_dim,
                hidden_size=audio_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.text_bi_lstm = nn.GRU(
                input_size=text_proj_dim,
                hidden_size=text_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.audio_attn = nn.MultiheadAttention(
                embed_dim=audio_proj_dim*2,
                num_heads=8,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.audio_simple_att_proj = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)

            self.text_attn = nn.MultiheadAttention(
                embed_dim=text_proj_dim*2,
                num_heads=8,
                dropout=text_proj_dropout,
                batch_first=True,
            )

            self.text_simple_att_proj = nn.Linear(text_proj_dim*2, text_proj_dim*2)

        self.use_hcam = use_hcam
        if use_hcam:
            print("Using Hierarchical Cross Attention Model (HCAM)!")
            self.audio_context_gru = nn.GRU(
                input_size=audio_proj_dim,
                hidden_size=audio_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )
            self.text_context_gru = nn.GRU(
                input_size=text_proj_dim,
                hidden_size=text_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )
            # Self‐attention after contextual GRU
            self.audio_self_attn = nn.MultiheadAttention(
                embed_dim=audio_proj_dim*2,  # because bidirectional
                num_heads=8,
                batch_first=True
            )
            self.text_self_attn = nn.MultiheadAttention(
                embed_dim=text_proj_dim*2,
                num_heads=8,
                batch_first=True
            )
            self.audio_fc_after_self = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
            self.audio_ln_after_self = nn.LayerNorm(audio_proj_dim*2)

            self.text_fc_after_self = nn.Linear(text_proj_dim*2, text_proj_dim*2)
            self.text_ln_after_self = nn.LayerNorm(text_proj_dim*2)

            # Cross‐attention blocks (audio→text and text→audio)
            self.cross_attn_a2t = nn.MultiheadAttention(
                embed_dim=audio_proj_dim*2,
                num_heads=8,
                batch_first=True
            )
            self.cross_attn_t2a = nn.MultiheadAttention(
                embed_dim=text_proj_dim*2,
                num_heads=8,
                batch_first=True
            )
            # Post cross‐attn transformations
            self.audio_fc_after_cross = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
            self.text_fc_after_cross = nn.Linear(text_proj_dim*2, text_proj_dim*2)
            self.audio_ln_after_cross = nn.LayerNorm(audio_proj_dim*2)
            self.text_ln_after_cross = nn.LayerNorm(text_proj_dim*2)

            # Projection layers for final pooling
            self.audio_attentive_pooling_proj = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
            self.text_attentive_pooling_proj = nn.Linear(text_proj_dim*2, text_proj_dim*2)

        self.use_mdat = use_mdat
        if use_mdat:
            print("Using MDAT (Graph-Att + Co-Att + optional Tx-Encoder).")
            self.audio_graph_attn = GraphAttentionLayer(
                in_features=audio_proj_dim,
                out_features=audio_proj_dim,
            )
            self.text_graph_attn = GraphAttentionLayer(
                in_features=text_proj_dim,
                out_features=text_proj_dim,
            )
            # Co-Attention
            self.co_attention = CoAttentionLayer(d_model=audio_proj_dim)
            # Optional final Transformer Encoders (as in the paper)
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_proj_dim,
                nhead=8,
                dim_feedforward=audio_proj_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )
            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_proj_dim,
                nhead=8,
                dim_feedforward=text_proj_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

            # Projection layers for final pooling
            self.audio_attentive_pooling_proj = nn.Linear(audio_proj_dim, audio_proj_dim)
            self.text_attentive_pooling_proj = nn.Linear(text_proj_dim, text_proj_dim)

        self.use_mdat_multihead = use_mdat_multihead
        if use_mdat_multihead:
            print("Using MDAT with Multi-Head Cross-Attention!")
            self.audio_graph_attn = GraphAttentionLayer(
                in_features=audio_proj_dim,
                out_features=audio_proj_dim,
            )
            self.text_graph_attn = GraphAttentionLayer(
                in_features=text_proj_dim,
                out_features=text_proj_dim,
            )
            # Multihead cross-attention layers
            self.mda_audio_to_text = nn.MultiheadAttention(
                embed_dim=audio_proj_dim,
                num_heads=8,               # (Adjust as desired)
                dropout=audio_proj_dropout,
                batch_first=True
            )
            self.mda_text_to_audio = nn.MultiheadAttention(
                embed_dim=text_proj_dim,
                num_heads=8,               # (Adjust as desired)
                dropout=text_proj_dropout,
                batch_first=True
            )

            # Optional final Transformer Encoders (as in the paper)
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_proj_dim,
                nhead=8,
                dim_feedforward=audio_proj_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )
            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_proj_dim,
                nhead=8,
                dim_feedforward=text_proj_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

            self.audio_fc_after_cross = nn.Linear(audio_proj_dim, audio_proj_dim)
            self.text_fc_after_cross = nn.Linear(text_proj_dim, text_proj_dim)

            self.audio_ln_after_cross = nn.LayerNorm(audio_proj_dim)
            self.text_ln_after_cross = nn.LayerNorm(text_proj_dim)

            # Projection layers for final pooling
            self.audio_attentive_pooling_proj = nn.Linear(audio_proj_dim, audio_proj_dim)
            self.text_attentive_pooling_proj = nn.Linear(text_proj_dim, text_proj_dim)

        if use_swiglu_mlp:
            print("Using SwishGLU MLP!!!!!!!!!!!")
            self.mlp = MLP_SwiGLU(
                input_size=mlp_input_dim,
                hidden_dim=mlp_hidden_dim,
                output_size=mlp_output_size,
                dropout=mlp_dropout,
            )
        else:
            # MLP
            self.mlp = MLPBase(
                input_size=mlp_input_dim,
                hidden_dim=mlp_hidden_dim,
                num_layers=mlp_num_layers,
                output_size=mlp_output_size,
                dropout=mlp_dropout,
                activation_func=mlp_activation_func,
            )

    def _apply_pooling(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        Masks are optional [B,T] padding masks (1 = valid) used by mean pooling.
        """
        # Audio Modality
        if self.audio_pooling_strategy == "attpool":
            audio_embeddings = self.audio_attpool(audio_hidden_states, audio_mask)
        else:
            audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)

        # Text Modality
        if self.text_pooling_strategy == "attpool":
            text_embeddings = self.text_attpool(text_hidden_states, text_mask)
        else:
            text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)

        return audio_embeddings, text_embeddings

    def apply_transformer_enc(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)

        # Transformer Encoder (padded positions are excluded from attention)
        audio_hidden_states = self.audio_trans_enc(audio_hidden_states, src_key_padding_mask=key_padding_mask(audio_mask))
        text_hidden_states = self.text_trans_enc(text_hidden_states, src_key_padding_mask=key_padding_mask(text_mask))

        # Mean pooling over the valid frames/tokens
        audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)

        return audio_embeddings, text_embeddings

    def apply_bi_lstm_cross_attn(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        """
        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)

        # Bi-LSTM (packed, so padding doesn't run through the recurrence)
        audio_hidden_states = run_rnn(self.audio_bi_lstm, audio_hidden_states, audio_mask)
        text_hidden_states = run_rnn(self.text_bi_lstm, text_hidden_states, text_mask)

        # Multihead Attention (padded keys are ignored)
        att_audio_hidden_states, _ = self.audio_attn(
            audio_hidden_states, text_hidden_states, text_hidden_states,
            key_padding_mask=key_padding_mask(text_mask),
        )
        att_text_hidden_states, _ = self.text_attn(
            text_hidden_states, audio_hidden_states, audio_hidden_states,
            key_padding_mask=key_padding_mask(audio_mask),
        )

        audio_hidden_states = audio_hidden_states + att_audio_hidden_states
        text_hidden_states = text_hidden_states + att_text_hidden_states

        # Attention pooling
        audio_att = self.audio_simple_att_proj(audio_hidden_states)
        text_att = self.text_simple_att_proj(text_hidden_states)

        audio_weights = masked_softmax(audio_att, audio_mask, dim=1)
        text_weights = masked_softmax(text_att, text_mask, dim=1)

        audio_embeddings = torch.sum(audio_weights * audio_hidden_states, dim=1)
        text_embeddings = torch.sum(text_weights * text_hidden_states, dim=1)

        return audio_embeddings, text_embeddings

    def apply_hcam(self, audio_hidden_states, text_hidden_states, audio_mask=None, text_mask=None):
        """
        Implements a simplified “HCAM” pipeline:
          1) Project each modality.
          2) Contextual Bi‐GRU for each (Stage II style).
          3) Self‐attention on each modality.
          4) Cross‐attention between modalities.
          5) Final pooling + optional concatenation into a single embedding.
        """
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B,T,a_proj]
        T = self.text_proj(text_hidden_states)    # [B,T,t_proj]

        # GRU for contextual information
        A = run_rnn(self.audio_context_gru, A, audio_mask)  # [B,T,2*a_proj]
        T = run_rnn(self.text_context_gru, T, text_mask)    # [B,T,2*t_proj]

        # Audio Self‐attention
        A_sa, _ = self.audio_self_attn(A, A, A, key_padding_mask=key_padding_mask(audio_mask))
        A = A + A_sa
        A_fc = self.audio_fc_after_self(A)
        # Skip connection
        A = A + A_fc
        A = self.audio_ln_after_self(A)

        # Text Self‐attention
        T_sa, _ = self.text_self_attn(T, T, T, key_padding_mask=key_padding_mask(text_mask))
        T = T + T_sa
        T_fc = self.text_fc_after_self(T)
        # Skip connection
        T = T + T_fc
        T = self.text_ln_after_self(T)

        # Audio Cross‐attention
        A_ca, _ = self.cross_attn_a2t(A, T, T, key_padding_mask=key_padding_mask(text_mask))  # cross from text
        A = A + A_ca
        A_fc2 = self.audio_fc_after_cross(A)
        A = A + A_fc2
        A = self.audio_ln_after_cross(A)

        # Text Cross‐attention
        T_ca, _ = self.cross_attn_t2a(T, A, A, key_padding_mask=key_padding_mask(audio_mask))
        T = T + T_ca
        T_fc2 = self.text_fc_after_cross(T)
        T = T + T_fc2
        T = self.text_ln_after_cross(T)

        # Attention pooling
        A_weigths = masked_softmax(self.audio_attentive_pooling_proj(A), audio_mask, dim=1)
        T_weigths = masked_softmax(self.text_attentive_pooling_proj(T), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weigths * A, dim=1)
        text_embeddings = torch.sum(T_weigths * T, dim=1)

        return audio_embeddings, text_embeddings

    def apply_mdat(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Implements the MDAT pipeline:
          1) Project audio/text
          2) Graph Attention for each modality
          3) Co-Attention across modalities
          4) Transformer Encoder layers (per modality)
          5) Pool the final sequences (e.g. mean)
        """
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B, Ta, Da]
        T = self.text_proj(text_hidden_states)    # [B, Tt, Dt]

        # Graph attention for each modality
        A_g = self.audio_graph_attn(A, audio_mask)  # [B, Ta, Da]
        T_g = self.text_graph_attn(T, text_mask)    # [B, Tt, Dt]

        # Co-attention
        coA, coT = self.co_attention(A_g, T_g, audio_mask, text_mask)  # [B, Ta, Da], [B, Tt, Dt]

        # Skip connections
        A_co = A_g + coA
        T_co = T_g + coT

        # Transformer encoders
        A_enc = self.audio_trans_enc(A_co, src_key_padding_mask=key_padding_mask(audio_mask))  # [B, Ta, Da]
        T_enc = self.text_trans_enc(T_co, src_key_padding_mask=key_padding_mask(text_mask))    # [B, Tt, Dt]

        # Attentive pooling
        A_weigths = masked_softmax(self.audio_attentive_pooling_proj(A_enc), audio_mask, dim=1)
        T_weigths = masked_softmax(self.text_attentive_pooling_proj(T_enc), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weigths * A_enc, dim=1)
        text_embeddings = torch.sum(T_weigths * T_enc, dim=1)

        return audio_embeddings, text_embeddings

    def apply_mdat_multihead(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> (torch.Tensor, torch.Tensor):
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B, Ta, Da]
        T = self.text_proj(text_hidden_states)    # [B, Tt, Dt]

        # Graph Attention (optional)
        A_g = self.audio_graph_attn(A, audio_mask)  # [B, Ta, Da]
        T_g = self.text_graph_attn(T, text_mask)    # [B, Tt, Dt]

        # Multi-head cross-attention
        #    Audio attends to text
        #    Query=A_g, Key=Value=T_g => "What does audio learn from text?"
        A_co, _ = self.mda_audio_to_text(A_g, T_g, T_g, key_padding_mask=key_padding_mask(text_mask))
        A_co = A_co + A_g  # skip connection
        A_fc = self.audio_fc_after_cross(A_co)
        A_co = A_co + A_fc # skip connection
        A_co = self.audio_ln_after_cross(A_co)

        #    Text attends to audio
        #    Query=T_g, Key=Value=A_g => "What does text learn from audio?"
        T_co, _ = self.mda_text_to_audio(T_g, A_g, A_g, key_padding_mask=key_padding_mask(audio_mask))
        T_co = T_co + T_g  # skip connection
        T_fc = self.text_fc_after_cross(T_co)
        T_co = T_co + T_fc # skip connection
        T_co = self.text_ln_after_cross(T_co)

        # Apply a Transformer Encoder Layer to each modality
        A_enc = self.audio_trans_enc(A_co, src_key_padding_mask=key_padding_mask(audio_mask))  # [B, Ta, Da]
        T_enc = self.text_trans_enc(T_co, src_key_padding_mask=key_padding_mask(text_mask))    # [B, Tt, Dt]

        # Attentive pooling
        #    Make a learnable linear => produce attention weights, softmax, sum
        A_weights = masked_softmax(self.audio_attentive_pooling_proj(A_enc), audio_mask, dim=1)
        T_weights = masked_softmax(self.text_attentive_pooling_proj(T_enc), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weights * A_enc, dim=1)  # [B, Da]
        text_embeddings  = torch.sum(T_weights * T_enc, dim=1)  # [B, Dt]

        return audio_embeddings, text_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BimodalEmbeddingCollate returns (audio, text, audio_lengths, text_lengths)
        audio_hidden_states, text_hidden_states = x[0], x[1]
        audio_mask = text_mask = None
        if len(x) == 4:
            audio_mask = lengths_to_mask(x[2], audio_hidden_states.shape[1])
            text_mask = lengths_to_mask(x[3], text_hidden_states.shape[1])
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_hcam:
            audio_embeddings, text_embeddings = self.apply_hcam(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_mdat:
            audio_embeddings, text_embeddings = self.apply_mdat(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_mdat_multihead:
            audio_embeddings, text_embeddings = self.apply_mdat_multihead(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        else:
            # Apply layer weighting (mean pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings = self._apply_pooling(
                audio_hidden_states, text_hidden_states, audio_mask, text_mask
            )
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)

            if self.use_attpool_after_proj:
                # use sigmoid to get weights for audio and text embeddings
                audio_embeddings_sw = torch.sigmoid(audio_embeddings)
                text_embeddings_sw = torch.sigmoid(text_embeddings)

                audio_embeddings = audio_embeddings * audio_embeddings_sw
                text_embeddings = text_embeddings * text_embeddings_sw

        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings), dim=-1)  # [B,AF+TF]

        # check the dim spected by the MLP
        # print("MLP Input Dim:", self.mlp.input_size)
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)

        if self.cka_module is not None:
            cka_loss = self.cka_module(audio_embeddings, text_embeddings)
            return logits, cka_loss

        return logits


class SERBimodalEmbeddingMelSpecModel(SERBimodalEmbeddingModel):
    """
    Model that uses the last layer of the embeddings model.

    It does not apply layer weighting strategies.
    """

    def __init__(
        self,
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.2,
        mel_spec_encoder_freeze_backbone: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        # MelSpec embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio = x[2]
        # Waveform lengths (6-element input from BimodalEmbeddingMelSpecCollate)
        wav_lengths = x[5] if len(x) == 6 else None
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BimodalEmbeddingMelSpecCollate returns (audio, text, wavs, audio_lengths, text_lengths, wav_lengths)
        audio_hidden_states, text_hidden_states = x[0], x[1]
        audio_mask = text_mask = None
        if len(x) == 6:
            audio_mask = lengths_to_mask(x[3], audio_hidden_states.shape[1])
            text_mask = lengths_to_mask(x[4], text_hidden_states.shape[1])
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
        else:
            # Apply layer weighting (pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings = self._apply_pooling(audio_hidden_states, text_hidden_states, audio_mask, text_mask)
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
         # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, mel_spec_embeddings), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits



class SERBimodalEmbeddingF0Model(SERBimodalEmbeddingModel):
    """
    Model that uses the last layer of the embeddings model.

    It does not apply layer weighting strategies.
    """

    def __init__(
        self,
        # F0 params
        num_f0_bins: int = 256,
        f0_embedding_dim: int = 256,
        f0_proj_size: int = 512,
        f0_proj_dropout: float = 0.5,
        f0_pooling_strategy: str = "mean",
        use_cross_f0_attn: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        # MelSpec embedding
        self.f0_embedding = nn.Embedding(num_f0_bins+1, f0_embedding_dim) # +1 for padding token

        # F0 projection
        self.f0_proj = nn.Sequential(
            nn.Linear(f0_embedding_dim, f0_proj_size),
            nn.ReLU(),
            nn.Dropout(f0_proj_dropout),
        )

        if self.use_transformer_enc:
            self.f0_trans_enc = nn.TransformerEncoderLayer(
                d_model=f0_proj_size,
                nhead=1,
                dim_feedforward=f0_proj_size*4,
                dropout=f0_proj_dropout,
                batch_first=True
            )

        self.use_cross_f0_attn = use_cross_f0_attn
        if self.use_bi_lstm_cross_attn and use_cross_f0_attn:
            print("Using Bi-LSTM Cross Attention for F0!")
            self.f0_bi_lstm = nn.GRU(
                input_size=f0_proj_size,
                hidden_size=f0_proj_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.f0_attn = nn.MultiheadAttention(
                embed_dim=f0_proj_size*2,
                num_heads=8,
                dropout=f0_proj_dropout,
                batch_first=True
            )

            self.f0_simple_att_proj = nn.Linear(f0_proj_size*2, f0_proj_size*2)

        if self.use_hcam and use_cross_f0_attn:
            print("Using Hierarchical Cross Attention Model (HCAM) for F0!")
            self.f0_context_gru = nn.GRU(
                input_size=f0_proj_size,
                hidden_size=f0_proj_size,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.f0_self_attn = nn.MultiheadAttention(
                embed_dim=f0_proj_size*2,
                num_heads=8,
                batch_first=True
            )

            self.f0_fc_after_self = nn.Linear(f0_proj_size*2, f0_proj_size*2)
            self.f0_ln_after_self = nn.LayerNorm(f0_proj_size*2)

            self.f0_attn = nn.MultiheadAttention(
                embed_dim=f0_proj_size*2,
                num_heads=8,
                batch_first=True
            )

            self.f0_fc_after_cross = nn.Linear(f0_proj_size*2, f0_proj_size*2)
            self.f0_ln_after_cross = nn.LayerNorm(f0_proj_size*2)

            self.f0_attentive_pooling_proj = nn.Linear(f0_proj_size*2, f0_proj_size*2)

        if self.use_mdat and use_cross_f0_attn:
            print("Using MDAT (Graph-Att + Co-Att for F0!)")
            # Graph Attention for f0
            self.f0_graph_attn = GraphAttentionLayer(
                in_features=f0_proj_size,
                out_features=f0_proj_size,
            )

            # Co-Attention for f0
            self.f0_co_attention = CoAttentionLayer(d_model=f0_proj_size)

            # Optional final Transformer Encoders (as in the paper)
            self.f0_trans_enc = nn.TransformerEncoderLayer(
                d_model=f0_proj_size,
                nhead=8,
                dim_feedforward=f0_proj_size*4,
                dropout=f0_proj_dropout,
                batch_first=True
            )

            # Projection layers for final pooling
            self.f0_attentive_pooling_proj = nn.Linear(f0_proj_size, f0_proj_size)

        self.f0_pooling_strategy = f0_pooling_strategy
        if f0_pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.f0_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

    def _apply_pooling(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply the chosen layer_weight_strategy.
        After weighting:
        - per_layer: [B,F] -> reshape to [B,1,F]
        - weighted_sum: [B,F] -> reshape to [B,1,F]
        - transformer: [B,F] -> reshape to [B,1,F]
        Masks are optional [B,T] padding masks (1 = valid) used by mean pooling.
        """
        # Audio Modality
        if self.audio_pooling_strategy == "attpool":
            audio_embeddings = self.audio_attpool(audio_hidden_states, audio_mask)
        else:
            audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)

        # Text Modality
        if self.text_pooling_strategy == "attpool":
            text_embeddings = self.text_attpool(text_hidden_states, text_mask)
        else:
            text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)

        # F0 Modality
        if self.f0_pooling_strategy == "attpool":
            f0_embeddings = self.f0_attpool(f0_hidden_states, f0_mask)
        else:
            f0_embeddings = masked_mean(f0_hidden_states, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_transformer_enc(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)
        f0_hidden_states = self.f0_proj(f0_hidden_states)

        # Transformer Encoder
        audio_hidden_states = self.audio_trans_enc(audio_hidden_states, src_key_padding_mask=key_padding_mask(audio_mask))
        text_hidden_states = self.text_trans_enc(text_hidden_states, src_key_padding_mask=key_padding_mask(text_mask))
        f0_hidden_states = self.f0_trans_enc(f0_hidden_states, src_key_padding_mask=key_padding_mask(f0_mask))

        # Mean pooling over the valid frames/tokens
        audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)
        f0_embeddings = masked_mean(f0_hidden_states, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_bi_lstm_cross_attn(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)
        f0_hidden_states = self.f0_proj(f0_hidden_states)

        # Bi-LSTM
        audio_hidden_states = run_rnn(self.audio_bi_lstm, audio_hidden_states, audio_mask)
        text_hidden_states = run_rnn(self.text_bi_lstm, text_hidden_states, text_mask)

        # Multihead Attention (padded keys are ignored)
        att_audio_hidden_states, _ = self.audio_attn(
            audio_hidden_states, text_hidden_states, text_hidden_states,
            key_padding_mask=key_padding_mask(text_mask),
        )
        att_text_hidden_states, _ = self.text_attn(
            text_hidden_states, audio_hidden_states, audio_hidden_states,
            key_padding_mask=key_padding_mask(audio_mask),
        )

        audio_hidden_states = audio_hidden_states + att_audio_hidden_states
        text_hidden_states = text_hidden_states + att_text_hidden_states

        if self.use_cross_f0_attn:
            # Bi-LSTM
            f0_hidden_states = run_rnn(self.f0_bi_lstm, f0_hidden_states, f0_mask)

            # Multihead Attention (padded keys are ignored)
            att_f0_hidden_states_audio, _ = self.f0_attn(
                f0_hidden_states, audio_hidden_states, audio_hidden_states,
                key_padding_mask=key_padding_mask(audio_mask),
            )
            att_f0_hidden_states_text, _ = self.f0_attn(
                f0_hidden_states, text_hidden_states, text_hidden_states,
                key_padding_mask=key_padding_mask(text_mask),
            )

            # Attention pooling
            f0_hidden_states = f0_hidden_states + att_f0_hidden_states_audio + att_f0_hidden_states_text
            f0_att = self.f0_simple_att_proj(f0_hidden_states)
            f0_weights = masked_softmax(f0_att, f0_mask, dim=1)
            f0_embeddings = torch.sum(f0_weights * f0_hidden_states, dim=1)
        else:
            f0_embeddings = masked_mean(f0_hidden_states, f0_mask, dim=1)

        audio_att = self.audio_simple_att_proj(audio_hidden_states)
        text_att = self.text_simple_att_proj(text_hidden_states)

        audio_weights = masked_softmax(audio_att, audio_mask, dim=1)
        text_weights = masked_softmax(text_att, text_mask, dim=1)

        audio_embeddings = torch.sum(audio_weights * audio_hidden_states, dim=1)
        text_embeddings = torch.sum(text_weights * text_hidden_states, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_hcam(self, audio_hidden_states, text_hidden_states, f0_hidden_states, audio_mask=None, text_mask=None, f0_mask=None):
        """
        Implements a simplified “HCAM” pipeline:
          1) Project each modality.
          2) Contextual Bi‐GRU for each (Stage II style).
          3) Self‐attention on each modality.
          4) Cross‐attention between modalities.
          5) Final pooling + optional concatenation into a single embedding.
        """
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B,T,a_proj]
        T = self.text_proj(text_hidden_states)    # [B,T,t_proj]
        F0 = self.f0_proj(f0_hidden_states)       # [B,T,f0_proj]

        # GRU for contextual information
        A = run_rnn(self.audio_context_gru, A, audio_mask)  # [B,T,2*a_proj]
        T = run_rnn(self.text_context_gru, T, text_mask)    # [B,T,2*t_proj]

        # Audio Self‐attention
        A_sa, _ = self.audio_self_attn(A, A, A, key_padding_mask=key_padding_mask(audio_mask))
        A = A + A_sa
        A_fc = self.audio_fc_after_self(A)
        # Skip connection
        A = A + A_fc
        A = self.audio_ln_after_self(A)

        # Text Self‐attention
        T_sa, _ = self.text_self_attn(T, T, T, key_padding_mask=key_padding_mask(text_mask))
        T = T + T_sa
        T_fc = self.text_fc_after_self(T)
        # Skip connection
        T = T + T_fc
        T = self.text_ln_after_self(T)

        # Audio Cross‐attention
        A_ca, _ = self.cross_attn_a2t(A, T, T, key_padding_mask=key_padding_mask(text_mask))  # cross from text
        A = A + A_ca
        A_fc2 = self.audio_fc_after_cross(A)
        A = A + A_fc2
        A = self.audio_ln_after_cross(A)

        # Text Cross‐attention
        T_ca, _ = self.cross_attn_t2a(T, A, A, key_padding_mask=key_padding_mask(audio_mask))
        T = T + T_ca
        T_fc2 = self.text_fc_after_cross(T)
        T = T + T_fc2
        T = self.text_ln_after_cross(T)

        # Attention pooling
        A_weigths = masked_softmax(self.audio_attentive_pooling_proj(A), audio_mask, dim=1)
        T_weigths = masked_softmax(self.text_attentive_pooling_proj(T), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weigths * A, dim=1)
        text_embeddings = torch.sum(T_weigths * T, dim=1)

        if self.use_cross_f0_attn:
            # GRU for contextual information
            F0 = run_rnn(self.f0_context_gru, F0, f0_mask)  # [B,T,2*f0_proj]

            # F0 Self‐attention
            F0_sa, _ = self.f0_self_attn(F0, F0, F0, key_padding_mask=key_padding_mask(f0_mask))
            F0 = F0 + F0_sa
            F0_fc = self.f0_fc_after_self(F0)
            # Skip connection
            F0 = F0 + F0_fc
            F0 = self.f0_ln_after_self(F0)

            # F0-Audio Cross‐attention
            F0_ca_A, _ = self.f0_attn(F0, A, A, key_padding_mask=key_padding_mask(audio_mask))
            F0_A = F0 + F0_ca_A
            F0_fc_A = self.f0_fc_after_cross(F0_A)
            F0_A = F0_A + F0_fc_A
            F0_A = self.f0_ln_after_cross(F0_A)

            # F0-Text Cross‐attention
            F0_ca_T, _ = self.f0_attn(F0, T, T, key_padding_mask=key_padding_mask(text_mask))
            F0_T = F0 + F0_ca_T
            F0_fc_T = self.f0_fc_after_cross(F0_T)
            F0_T = F0_T + F0_fc_T
            F0_T = self.f0_ln_after_cross(F0_T)

            # Attention pooling
            F0 = F0 + F0_A + F0_T

            # Attention pooling
            F0_weigths = masked_softmax(self.f0_attentive_pooling_proj(F0), f0_mask, dim=1)
            f0_embeddings = torch.sum(F0_weigths * F0, dim=1)
        else:
            f0_embeddings = masked_mean(F0, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_mdat(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Implements the MDAT pipeline:
          1) Project audio/text
          2) Graph Attention for each modality
          3) Co-Attention across modalities
          4) Transformer Encoder layers (per modality)
          5) Pool the final sequences (e.g. mean)
        """
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B, Ta, Da]
        T = self.text_proj(text_hidden_states)    # [B, Tt, Dt]
        F0 = self.f0_proj(f0_hidden_states)       # [B, Tf, Df]

        # Graph attention for each modality
        A_g = self.audio_graph_attn(A, audio_mask)  # [B, Ta, Da]
        T_g = self.text_graph_attn(T, text_mask)    # [B, Tt, Dt]

        # Co-attention
        coA, coT = self.co_attention(A_g, T_g, audio_mask, text_mask)  # [B, Ta, Da], [B, Tt, Dt]

        # Skip connections
        A_co = A_g + coA
        T_co = T_g + coT

        # Transformer encoders
        A_enc = self.audio_trans_enc(A_co, src_key_padding_mask=key_padding_mask(audio_mask))  # [B, Ta, Da]
        T_enc = self.text_trans_enc(T_co, src_key_padding_mask=key_padding_mask(text_mask))    # [B, Tt, Dt]

        # Attentive pooling
        A_weigths = masked_softmax(self.audio_attentive_pooling_proj(A_enc), audio_mask, dim=1)
        T_weigths = masked_softmax(self.text_attentive_pooling_proj(T_enc), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weigths * A_enc, dim=1)
        text_embeddings = torch.sum(T_weigths * T_enc, dim=1)

        if self.use_cross_f0_attn:
            # Graph attention for f0
            F0_g = self.f0_graph_attn(F0, f0_mask)

            # Co-Attention for f0 and audio
            coF0, coA = self.f0_co_attention(F0_g, A_g, f0_mask, audio_mask)
            F0_co_A = F0_g + coF0

            # Co-Attention for f0 and text
            coF0, coT = self.f0_co_attention(F0_g, T_g, f0_mask, text_mask)
            F0_co_T = F0_g + coF0

            # Skip connections
            F0_co = F0_g + F0_co_A + F0_co_T

            # Transformer encoders
            F0_enc = self.f0_trans_enc(F0_co, src_key_padding_mask=key_padding_mask(f0_mask))  # [B, Tf, Df]

            # Attentive pooling
            F0_weigths = masked_softmax(self.f0_attentive_pooling_proj(F0_enc), f0_mask, dim=1)

            f0_embeddings = torch.sum(F0_weigths * F0_enc, dim=1)
        else:
            f0_embeddings = masked_mean(F0, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BimodalEmbeddingF0Collate returns (audio, text, f0, audio_lengths, text_lengths, f0_lengths)
        audio_hidden_states, text_hidden_states, f0 = x[0], x[1], x[2]
        audio_mask = text_mask = f0_mask = None
        if len(x) == 6:
            audio_mask = lengths_to_mask(x[3], audio_hidden_states.shape[1])
            text_mask = lengths_to_mask(x[4], text_hidden_states.shape[1])
            f0_mask = lengths_to_mask(x[5], f0.shape[1])
        f0_embeddings = self.f0_embedding(f0)
        # check if model is using transformers base pooling
        masks = (audio_mask, text_mask, f0_mask)
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_hcam:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_hcam(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_mdat:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_mdat(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        else:
            # Apply layer weighting (mean pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings, f0_embeddings = self._apply_pooling(
                audio_hidden_states, text_hidden_states, f0_embeddings,
                audio_mask, text_mask, f0_mask,
            )
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
            # F0 projection
            f0_embeddings = self.f0_proj(f0_embeddings)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, f0_embeddings), dim=-1)  # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERBimodalEmbeddingF0MelSpecModel(SERBimodalEmbeddingF0Model):
    """
    Model that uses the last layer of the embeddings model.

    It does not apply layer weighting strategies.
    """

    def __init__(
        self,
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.2,
        mel_spec_encoder_freeze_backbone: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        # MelSpec embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio = x[3]
        # Waveform lengths (8-element input from BimodalEmbeddingF0MelSpecCollate)
        wav_lengths = x[7] if len(x) == 8 else None
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BimodalEmbeddingF0MelSpecCollate returns
        # (audio, text, f0, wavs, audio_lengths, text_lengths, f0_lengths, wav_lengths)
        audio_hidden_states, text_hidden_states, f0 = x[0], x[1], x[2]
        audio_mask = text_mask = f0_mask = None
        if len(x) == 8:
            audio_mask = lengths_to_mask(x[4], audio_hidden_states.shape[1])
            text_mask = lengths_to_mask(x[5], text_hidden_states.shape[1])
            f0_mask = lengths_to_mask(x[6], f0.shape[1])
        masks = (audio_mask, text_mask, f0_mask)
        f0_embeddings = self.f0_embedding(f0)
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_hcam:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_hcam(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_mdat:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_mdat(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        else:
            # Apply layer weighting (pooling ignores padded frames/tokens)
            audio_embeddings, text_embeddings, f0_embeddings = self._apply_pooling(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
            # F0 projection
            f0_embeddings = self.f0_proj(f0_embeddings)
        # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, f0_embeddings, mel_spec_embeddings), dim=-1) # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits


class SERDynamicAudioTextF0MelSpecModel(SERDynamicAudioTextModel):
    def __init__(
        self,
        # Audio projection
        audio_feat_dim: int = 1024,
        audio_proj_dim: int = 512,
        audio_proj_dropout: float = 0.5,
        # Text projection
        text_feat_dim: int = 1024,
        text_proj_dim: int = 512,
        text_proj_dropout: float = 0.5,
        # F0 params
        num_f0_bins: int = 256,
        f0_embedding_dim: int = 256,
        f0_proj_size: int = 512,
        f0_proj_dropout: float = 0.5,
        f0_pooling_strategy: str = "mean",
        # MelSpec encoder
        mel_spec_encoder_pretrained: bool = True,
        mel_spec_encoder_embedding_dim: int = 768,
        mel_spec_encoder_proj_size: int = 512,
        mel_spec_encoder_proj_dropout: float = 0.5,
        mel_spec_encoder_freeze_backbone: bool = False,
        # Use F0 Cross-Attention
        use_cross_f0_attn: bool = False,
        # use transformer encoder
        use_transformer_enc: bool = False,
        # use bi-lstm cross-attention pooling
        use_bi_lstm_cross_attn: bool = False,
        # use hierarchical cross-attention model
        use_hcam: bool = False,
        # use MDAT
        use_mdat: bool = False,
        # use Multi-Head Attention MDAT
        use_mdat_multihead: bool = False,
        use_mdat_multihead_gru: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)
        # Only one special pooling/fusion can be active at once.
        active_fusions = sum([use_transformer_enc, use_bi_lstm_cross_attn, use_hcam, use_mdat])
        if active_fusions > 1:
            raise ValueError(
                "Only one of {transformer, bi‐lstm cross‐attn, HCAM, MDAT} can be True."
            )

        # MelSpec embedding
        self.mel_spec_encoder = FineTuneCED(
            pretrained=mel_spec_encoder_pretrained,
            embedding_dim=mel_spec_encoder_embedding_dim,
            proj_size=mel_spec_encoder_proj_size,
            proj_dropout=mel_spec_encoder_proj_dropout,
            freeze_backbone_flag=mel_spec_encoder_freeze_backbone,
        )

        # Audio Projection layer
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_feat_dim, audio_proj_dim),
            nn.ReLU(),
            nn.Dropout(audio_proj_dropout),
        )

        # Text Projection layer
        self.text_proj = nn.Sequential(
            nn.Linear(text_feat_dim, text_proj_dim),
            nn.ReLU(),
            nn.Dropout(text_proj_dropout),
        )

        self.f0_embedding = nn.Embedding(num_f0_bins+1, f0_embedding_dim) # +1 for padding token

        # F0 projection
        self.f0_proj = nn.Sequential(
            nn.Linear(f0_embedding_dim, f0_proj_size),
            nn.ReLU(),
            nn.Dropout(f0_proj_dropout),
        )

        self.use_cross_f0_attn = use_cross_f0_attn

        self.use_transformer_enc = use_transformer_enc
        if use_transformer_enc:
            print("Using Transformer Encoder!")
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_proj_dim,
                nhead=1,
                dim_feedforward=audio_proj_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_proj_dim,
                nhead=1,
                dim_feedforward=text_proj_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

            self.f0_trans_enc = nn.TransformerEncoderLayer(
                d_model=f0_proj_size,
                nhead=1,
                dim_feedforward=f0_proj_size*4,
                dropout=f0_proj_dropout,
                batch_first=True
            )

        self.use_bi_lstm_cross_attn = use_bi_lstm_cross_attn
        if use_bi_lstm_cross_attn:
            print("Using Bi-LSTM Cross Attention!")
            self.audio_bi_lstm = nn.GRU(
                input_size=audio_proj_dim,
                hidden_size=audio_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.text_bi_lstm = nn.GRU(
                input_size=text_proj_dim,
                hidden_size=text_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )

            self.audio_attn = nn.MultiheadAttention(
                embed_dim=audio_proj_dim*2,
                num_heads=8,
                dropout=audio_proj_dropout,
                batch_first=True
            )

            self.audio_simple_att_proj = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)

            self.text_attn = nn.MultiheadAttention(
                embed_dim=text_proj_dim*2,
                num_heads=8,
                dropout=text_proj_dropout,
                batch_first=True,
            )

            self.text_simple_att_proj = nn.Linear(text_proj_dim*2, text_proj_dim*2)

            if use_cross_f0_attn:
                print("Using Bi-LSTM Cross Attention for F0!")
                self.f0_bi_lstm = nn.GRU(
                    input_size=f0_proj_size,
                    hidden_size=f0_proj_size,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True
                )

                self.f0_attn = nn.MultiheadAttention(
                    embed_dim=f0_proj_size*2,
                    num_heads=8,
                    dropout=f0_proj_dropout,
                    batch_first=True
                )

                self.f0_simple_att_proj = nn.Linear(f0_proj_size*2, f0_proj_size*2)

        self.use_hcam = use_hcam
        if use_hcam:
            print("Using Hierarchical Cross Attention Model (HCAM)!")
            self.audio_context_gru = nn.GRU(
                input_size=audio_proj_dim,
                hidden_size=audio_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )
            self.text_context_gru = nn.GRU(
                input_size=text_proj_dim,
                hidden_size=text_proj_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True
            )
            # Self‐attention after contextual GRU
            self.audio_self_attn = nn.MultiheadAttention(
                embed_dim=audio_proj_dim*2,  # because bidirectional
                num_heads=8,
                batch_first=True
            )
            self.text_self_attn = nn.MultiheadAttention(
                embed_dim=text_proj_dim*2,
                num_heads=8,
                batch_first=True
            )
            self.audio_fc_after_self = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
            self.audio_ln_after_self = nn.LayerNorm(audio_proj_dim*2)

            self.text_fc_after_self = nn.Linear(text_proj_dim*2, text_proj_dim*2)
            self.text_ln_after_self = nn.LayerNorm(text_proj_dim*2)

            # Cross‐attention blocks (audio→text and text→audio)
            self.cross_attn_a2t = nn.MultiheadAttention(
                embed_dim=audio_proj_dim*2,
                num_heads=8,
                batch_first=True
            )
            self.cross_attn_t2a = nn.MultiheadAttention(
                embed_dim=text_proj_dim*2,
                num_heads=8,
                batch_first=True
            )
            # Post cross‐attn transformations
            self.audio_fc_after_cross = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
            self.text_fc_after_cross = nn.Linear(text_proj_dim*2, text_proj_dim*2)
            self.audio_ln_after_cross = nn.LayerNorm(audio_proj_dim*2)
            self.text_ln_after_cross = nn.LayerNorm(text_proj_dim*2)

            # Projection layers for final pooling
            self.audio_attentive_pooling_proj = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
            self.text_attentive_pooling_proj = nn.Linear(text_proj_dim*2, text_proj_dim*2)

            if use_cross_f0_attn:
                print("Using Hierarchical Cross Attention Model (HCAM) for F0!")
                self.f0_context_gru = nn.GRU(
                    input_size=f0_proj_size,
                    hidden_size=f0_proj_size,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True
                )

                self.f0_self_attn = nn.MultiheadAttention(
                    embed_dim=f0_proj_size*2,
                    num_heads=8,
                    batch_first=True
                )

                self.f0_fc_after_self = nn.Linear(f0_proj_size*2, f0_proj_size*2)
                self.f0_ln_after_self = nn.LayerNorm(f0_proj_size*2)

                self.f0_attn = nn.MultiheadAttention(
                    embed_dim=f0_proj_size*2,
                    num_heads=8,
                    batch_first=True
                )

                self.f0_fc_after_cross = nn.Linear(f0_proj_size*2, f0_proj_size*2)
                self.f0_ln_after_cross = nn.LayerNorm(f0_proj_size*2)

                self.f0_attentive_pooling_proj = nn.Linear(f0_proj_size*2, f0_proj_size*2)

        self.f0_pooling_strategy = f0_pooling_strategy
        if f0_pooling_strategy == "attpool":
            # AttentiveStatisticsPooling requires initialization once we know F
            # Which is half of the MLP input dimension because we concatenate mean and std
            # Consider that mlp_input_dim is always equal to the F dimension of the embeddings
            self.f0_attpool = AttentiveStatisticsPooling(input_size=int(mlp_input_dim/2))

        self.use_mdat = use_mdat
        if use_mdat:
            print("Using MDAT (Graph-Att + Co-Att + optional Tx-Encoder).")
            self.audio_graph_attn = GraphAttentionLayer(
                in_features=audio_proj_dim,
                out_features=audio_proj_dim,
            )
            self.text_graph_attn = GraphAttentionLayer(
                in_features=text_proj_dim,
                out_features=text_proj_dim,
            )
            # Co-Attention
            self.co_attention = CoAttentionLayer(d_model=audio_proj_dim)
            # Optional final Transformer Encoders (as in the paper)
            self.audio_trans_enc = nn.TransformerEncoderLayer(
                d_model=audio_proj_dim,
                nhead=8,
                dim_feedforward=audio_proj_dim*4,
                dropout=audio_proj_dropout,
                batch_first=True
            )
            self.text_trans_enc = nn.TransformerEncoderLayer(
                d_model=text_proj_dim,
                nhead=8,
                dim_feedforward=text_proj_dim*4,
                dropout=text_proj_dropout,
                batch_first=True
            )

            # Projection layers for final pooling
            self.audio_attentive_pooling_proj = nn.Linear(audio_proj_dim, audio_proj_dim)
            self.text_attentive_pooling_proj = nn.Linear(text_proj_dim, text_proj_dim)

            self.use_mdat_multihead = use_mdat_multihead
            if use_mdat_multihead:
                print("Using MDAT with Multi-Head Cross-Attention!")
                # We can still reuse graph-attention or define a multi-head version
                self.audio_graph_attn = GraphAttentionLayer(
                    in_features=audio_proj_dim,
                    out_features=audio_proj_dim
                )
                self.text_graph_attn = GraphAttentionLayer(
                    in_features=text_proj_dim,
                    out_features=text_proj_dim
                )
                # Multihead cross-attention layers
                self.mda_audio_to_text = nn.MultiheadAttention(
                    embed_dim=audio_proj_dim,
                    num_heads=8,               # (Adjust as desired)
                    dropout=audio_proj_dropout,
                    batch_first=True
                )
                self.mda_text_to_audio = nn.MultiheadAttention(
                    embed_dim=text_proj_dim,
                    num_heads=8,               # (Adjust as desired)
                    dropout=text_proj_dropout,
                    batch_first=True
                )

                self.use_mdat_multihead_gru = use_mdat_multihead_gru
                if use_mdat_multihead_gru:
                    print("Using MDAT with Multi-Head Cross-Attention and GRU!")
                    self.audio_gru = nn.GRU(
                        input_size=audio_proj_dim,
                        hidden_size=audio_proj_dim,
                        num_layers=1,
                        batch_first=True,
                        bidirectional=True
                    )
                    self.text_gru = nn.GRU(
                        input_size=text_proj_dim,
                        hidden_size=text_proj_dim,
                        num_layers=1,
                        batch_first=True,
                        bidirectional=True
                    )

                    # Projection layers for final pooling
                    self.audio_attentive_pooling_proj_mha = nn.Linear(audio_proj_dim*2, audio_proj_dim*2)
                    self.text_attentive_pooling_proj_mha  = nn.Linear(text_proj_dim*2,  text_proj_dim*2)
                else:
                    # Optional TransformerEncoder layers (as in MDAT):
                    self.audio_trans_enc_mha = nn.TransformerEncoderLayer(
                        d_model=audio_proj_dim,
                        nhead=8,   # also multi-head
                        dim_feedforward=4 * audio_proj_dim,
                        dropout=audio_proj_dropout,
                        batch_first=True
                    )
                    self.text_trans_enc_mha = nn.TransformerEncoderLayer(
                        d_model=text_proj_dim,
                        nhead=8,   # also multi-head
                        dim_feedforward=4 * text_proj_dim,
                        dropout=text_proj_dropout,
                        batch_first=True
                    )

                    # Final learnable projection for attentive pooling
                    self.audio_attentive_pooling_proj_mha = nn.Linear(audio_proj_dim, audio_proj_dim)
                    self.text_attentive_pooling_proj_mha  = nn.Linear(text_proj_dim,  text_proj_dim)

    def _get_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        wavs_flag = False
        audio, text, f0 = x[0], x[1], x[2]
        if isinstance(audio, dict) and "whisper_feature" in audio:
            whisper_feature = audio["whisper_feature"]
            whisper_compression = audio["whisper_compression"]
            audio = whisper_feature
        # Remove "wavs" in case the model is Whisper
        if "wavs" in audio:
            wavs = audio.pop("wavs")
            wavs_flag = True
        if self.freeze_audio_backbone:
            with torch.no_grad():
                audio_hidden_states = self.audio_backbone(**audio).last_hidden_state
        else:
            audio_hidden_states = self.audio_backbone(**audio).last_hidden_state

        if "whisper" in self.audio_model_name.lower():
            audio_hidden_states = audio_hidden_states[:, : whisper_compression, :]

        if self.freeze_text_backbone:
            with torch.no_grad():
                text_hidden_states = self.text_backbone(**text).last_hidden_state
        else:
            text_hidden_states = self.text_backbone(**text).last_hidden_state

        if wavs_flag:
            audio["wavs"] = wavs

        return audio_hidden_states, text_hidden_states, f0

    def _get_mel_spec_embeddings(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio = x[0]
        if "whisper_feature" in audio:
            audio = audio["whisper_feature"]
        # Waveform lengths (5-element input from DynamicAudioTextF0MelSpecCollate)
        wav_lengths = x[4] if len(x) == 5 else None
        if "wavs" in audio:
            audio = audio["wavs"]
        # "input_features" is specific for whisper
        elif "input_features" in audio:
            audio = audio["input_features"]
        else:
            audio = audio["input_values"]
        # Lengths are in waveform samples, so they only apply to a waveform input
        if audio.dim() != 2 or wav_lengths is None or int(wav_lengths.max()) != audio.shape[-1]:
            wav_lengths = None
        mel_spec_embeddings = self.mel_spec_encoder(audio, lengths=wav_lengths)
        return mel_spec_embeddings

    def _get_padding_masks(self, x, audio_hidden_states, text_hidden_states, f0):
        """[B,T] padding masks for the audio frames, text tokens and F0 frames (None if unavailable)."""
        audio = x[0]
        if isinstance(audio, dict) and "whisper_feature" in audio:
            # Whisper: downsample the 3000 mel-frame mask to the 1500 encoder frames,
            # then crop it like the hidden states (see _get_embeddings)
            mel_mask = get_attention_mask(audio["whisper_feature"])
            audio_mask = None
            if mel_mask is not None:
                audio_mask = mel_mask[:, ::2][:, : audio_hidden_states.shape[1]]
        else:
            audio_mask = get_frame_mask(self.audio_backbone, audio, audio_hidden_states.shape[1])
        text_mask = get_frame_mask(self.text_backbone, x[1], text_hidden_states.shape[1])
        f0_mask = lengths_to_mask(x[3], f0.shape[1]) if len(x) == 5 else None
        return audio_mask, text_mask, f0_mask

    def _apply_pooling_3d(self, audio_hidden_states, text_hidden_states, f0_hidden_states,
                          audio_mask=None, text_mask=None, f0_mask=None):
        """
        Pools the [B,T,F] sequences of the three modalities over time, ignoring padding.
        (This model uses the backbones' last_hidden_state, so the parent's
        layer-weighting _apply_pooling, which expects [B,L,T,F], does not apply.)
        """
        if self.audio_pooling_strategy == "attpool":
            audio_embeddings = self.audio_attpool(audio_hidden_states, audio_mask)
        else:
            audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        if self.text_pooling_strategy == "attpool":
            text_embeddings = self.text_attpool(text_hidden_states, text_mask)
        else:
            text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)
        if self.f0_pooling_strategy == "attpool":
            f0_embeddings = self.f0_attpool(f0_hidden_states, f0_mask)
        else:
            f0_embeddings = masked_mean(f0_hidden_states, f0_mask, dim=1)
        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_transformer_enc(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)
        f0_hidden_states = self.f0_proj(f0_hidden_states)

        # Transformer Encoder
        audio_hidden_states = self.audio_trans_enc(audio_hidden_states, src_key_padding_mask=key_padding_mask(audio_mask))
        text_hidden_states = self.text_trans_enc(text_hidden_states, src_key_padding_mask=key_padding_mask(text_mask))
        f0_hidden_states = self.f0_trans_enc(f0_hidden_states, src_key_padding_mask=key_padding_mask(f0_mask))

        # Mean pooling over the valid frames/tokens
        audio_embeddings = masked_mean(audio_hidden_states, audio_mask, dim=1)
        text_embeddings = masked_mean(text_hidden_states, text_mask, dim=1)
        f0_embeddings = masked_mean(f0_hidden_states, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_bi_lstm_cross_attn(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Projection
        audio_hidden_states = self.audio_proj(audio_hidden_states)
        text_hidden_states = self.text_proj(text_hidden_states)
        f0_hidden_states = self.f0_proj(f0_hidden_states)

        # Bi-LSTM
        audio_hidden_states = run_rnn(self.audio_bi_lstm, audio_hidden_states, audio_mask)
        text_hidden_states = run_rnn(self.text_bi_lstm, text_hidden_states, text_mask)

        # Multihead Attention (padded keys are ignored)
        att_audio_hidden_states, _ = self.audio_attn(
            audio_hidden_states, text_hidden_states, text_hidden_states,
            key_padding_mask=key_padding_mask(text_mask),
        )
        att_text_hidden_states, _ = self.text_attn(
            text_hidden_states, audio_hidden_states, audio_hidden_states,
            key_padding_mask=key_padding_mask(audio_mask),
        )

        audio_hidden_states = audio_hidden_states + att_audio_hidden_states
        text_hidden_states = text_hidden_states + att_text_hidden_states

        if self.use_cross_f0_attn:
            # Bi-LSTM
            f0_hidden_states = run_rnn(self.f0_bi_lstm, f0_hidden_states, f0_mask)

            # Multihead Attention (padded keys are ignored)
            att_f0_hidden_states_audio, _ = self.f0_attn(
                f0_hidden_states, audio_hidden_states, audio_hidden_states,
                key_padding_mask=key_padding_mask(audio_mask),
            )
            att_f0_hidden_states_text, _ = self.f0_attn(
                f0_hidden_states, text_hidden_states, text_hidden_states,
                key_padding_mask=key_padding_mask(text_mask),
            )

            # Attention pooling
            f0_hidden_states = f0_hidden_states + att_f0_hidden_states_audio + att_f0_hidden_states_text
            f0_att = self.f0_simple_att_proj(f0_hidden_states)
            f0_weights = masked_softmax(f0_att, f0_mask, dim=1)
            f0_embeddings = torch.sum(f0_weights * f0_hidden_states, dim=1)
        else:
            f0_embeddings = masked_mean(f0_hidden_states, f0_mask, dim=1)

        audio_att = self.audio_simple_att_proj(audio_hidden_states)
        text_att = self.text_simple_att_proj(text_hidden_states)

        audio_weights = masked_softmax(audio_att, audio_mask, dim=1)
        text_weights = masked_softmax(text_att, text_mask, dim=1)

        audio_embeddings = torch.sum(audio_weights * audio_hidden_states, dim=1)
        text_embeddings = torch.sum(text_weights * text_hidden_states, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_hcam(self, audio_hidden_states, text_hidden_states, f0_hidden_states, audio_mask=None, text_mask=None, f0_mask=None):
        """
        Implements a simplified “HCAM” pipeline:
          1) Project each modality.
          2) Contextual Bi‐GRU for each (Stage II style).
          3) Self‐attention on each modality.
          4) Cross‐attention between modalities.
          5) Final pooling + optional concatenation into a single embedding.
        """
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B,T,a_proj]
        T = self.text_proj(text_hidden_states)    # [B,T,t_proj]
        F0 = self.f0_proj(f0_hidden_states)       # [B,T,f0_proj]

        # GRU for contextual information
        A = run_rnn(self.audio_context_gru, A, audio_mask)  # [B,T,2*a_proj]
        T = run_rnn(self.text_context_gru, T, text_mask)    # [B,T,2*t_proj]

        # Audio Self‐attention
        A_sa, _ = self.audio_self_attn(A, A, A, key_padding_mask=key_padding_mask(audio_mask))
        A = A + A_sa
        A_fc = self.audio_fc_after_self(A)
        # Skip connection
        A = A + A_fc
        A = self.audio_ln_after_self(A)

        # Text Self‐attention
        T_sa, _ = self.text_self_attn(T, T, T, key_padding_mask=key_padding_mask(text_mask))
        T = T + T_sa
        T_fc = self.text_fc_after_self(T)
        # Skip connection
        T = T + T_fc
        T = self.text_ln_after_self(T)

        # Audio Cross‐attention
        A_ca, _ = self.cross_attn_a2t(A, T, T, key_padding_mask=key_padding_mask(text_mask))  # cross from text
        A = A + A_ca
        A_fc2 = self.audio_fc_after_cross(A)
        A = A + A_fc2
        A = self.audio_ln_after_cross(A)

        # Text Cross‐attention
        T_ca, _ = self.cross_attn_t2a(T, A, A, key_padding_mask=key_padding_mask(audio_mask))
        T = T + T_ca
        T_fc2 = self.text_fc_after_cross(T)
        T = T + T_fc2
        T = self.text_ln_after_cross(T)

        # Attention pooling
        A_weigths = masked_softmax(self.audio_attentive_pooling_proj(A), audio_mask, dim=1)
        T_weigths = masked_softmax(self.text_attentive_pooling_proj(T), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weigths * A, dim=1)
        text_embeddings = torch.sum(T_weigths * T, dim=1)

        if self.use_cross_f0_attn:
            # GRU for contextual information
            F0 = run_rnn(self.f0_context_gru, F0, f0_mask)  # [B,T,2*f0_proj]

            # F0 Self‐attention
            F0_sa, _ = self.f0_self_attn(F0, F0, F0, key_padding_mask=key_padding_mask(f0_mask))
            F0 = F0 + F0_sa
            F0_fc = self.f0_fc_after_self(F0)
            # Skip connection
            F0 = F0 + F0_fc
            F0 = self.f0_ln_after_self(F0)

            # F0-Audio Cross‐attention
            F0_ca_A, _ = self.f0_attn(F0, A, A, key_padding_mask=key_padding_mask(audio_mask))
            F0_A = F0 + F0_ca_A
            F0_fc_A = self.f0_fc_after_cross(F0_A)
            F0_A = F0_A + F0_fc_A
            F0_A = self.f0_ln_after_cross(F0_A)

            # F0-Text Cross‐attention
            F0_ca_T, _ = self.f0_attn(F0, T, T, key_padding_mask=key_padding_mask(text_mask))
            F0_T = F0 + F0_ca_T
            F0_fc_T = self.f0_fc_after_cross(F0_T)
            F0_T = F0_T + F0_fc_T
            F0_T = self.f0_ln_after_cross(F0_T)

            # Attention pooling
            F0 = F0 + F0_A + F0_T

            # Attention pooling
            F0_weigths = masked_softmax(self.f0_attentive_pooling_proj(F0), f0_mask, dim=1)
            f0_embeddings = torch.sum(F0_weigths * F0, dim=1)
        else:
            f0_embeddings = masked_mean(F0, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def apply_mdat(
        self,
        audio_hidden_states: torch.Tensor,
        text_hidden_states: torch.Tensor,
        f0_hidden_states: torch.Tensor,
        audio_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        f0_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Implements the MDAT pipeline:
          1) Project audio/text
          2) Graph Attention for each modality
          3) Co-Attention across modalities
          4) Transformer Encoder layers (per modality)
          5) Pool the final sequences (e.g. mean)
        """
        # Projection
        A = self.audio_proj(audio_hidden_states)  # [B, Ta, Da]
        T = self.text_proj(text_hidden_states)    # [B, Tt, Dt]
        F0 = self.f0_proj(f0_hidden_states)       # [B, Tf, Df]

        # Graph attention for each modality
        A_g = self.audio_graph_attn(A, audio_mask)  # [B, Ta, Da]
        T_g = self.text_graph_attn(T, text_mask)    # [B, Tt, Dt]

        # Co-attention
        coA, coT = self.co_attention(A_g, T_g, audio_mask, text_mask)  # [B, Ta, Da], [B, Tt, Dt]

        # Skip connections
        A_co = A_g + coA
        T_co = T_g + coT

        # Transformer encoders
        A_enc = self.audio_trans_enc(A_co, src_key_padding_mask=key_padding_mask(audio_mask))  # [B, Ta, Da]
        T_enc = self.text_trans_enc(T_co, src_key_padding_mask=key_padding_mask(text_mask))    # [B, Tt, Dt]

        # Attentive pooling
        A_weigths = masked_softmax(self.audio_attentive_pooling_proj(A_enc), audio_mask, dim=1)
        T_weigths = masked_softmax(self.text_attentive_pooling_proj(T_enc), text_mask, dim=1)

        audio_embeddings = torch.sum(A_weigths * A_enc, dim=1)
        text_embeddings = torch.sum(T_weigths * T_enc, dim=1)

        if self.use_cross_f0_attn:
            # Graph attention for f0
            F0_g = self.f0_graph_attn(F0, f0_mask)

            # Co-Attention for f0 and audio
            coF0, coA = self.f0_co_attention(F0_g, A_g, f0_mask, audio_mask)
            F0_co_A = F0_g + coF0

            # Co-Attention for f0 and text
            coF0, coT = self.f0_co_attention(F0_g, T_g, f0_mask, text_mask)
            F0_co_T = F0_g + coF0

            # Skip connections
            F0_co = F0_g + F0_co_A + F0_co_T

            # Transformer encoders
            F0_enc = self.f0_trans_enc(F0_co, src_key_padding_mask=key_padding_mask(f0_mask))  # [B, Tf, Df]

            # Attentive pooling
            F0_weigths = masked_softmax(self.f0_attentive_pooling_proj(F0_enc), f0_mask, dim=1)

            f0_embeddings = torch.sum(F0_weigths * F0_enc, dim=1)
        else:
            f0_embeddings = masked_mean(F0, f0_mask, dim=1)

        return audio_embeddings, text_embeddings, f0_embeddings

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        audio_hidden_states, text_hidden_states, f0 = self._get_embeddings(x)
        # [B,T] padding masks (None when unavailable)
        masks = self._get_padding_masks(x, audio_hidden_states, text_hidden_states, f0)
        f0_embeddings = self.f0_embedding(f0)
        # check if model is using transformers base pooling
        if self.use_transformer_enc:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_transformer_enc(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_bi_lstm_cross_attn:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_bi_lstm_cross_attn(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_hcam:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_hcam(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        elif self.use_mdat:
            audio_embeddings, text_embeddings, f0_embeddings = self.apply_mdat(audio_hidden_states, text_hidden_states, f0_embeddings, *masks)
        else:
            # Pool over time (ignoring padded frames/tokens)
            audio_embeddings, text_embeddings, f0_embeddings = self._apply_pooling_3d(
                audio_hidden_states, text_hidden_states, f0_embeddings, *masks
            )
            # Audio projection
            audio_embeddings = self.audio_proj(audio_embeddings)
            # Text projection
            text_embeddings = self.text_proj(text_embeddings)
            # F0 projection
            f0_embeddings = self.f0_proj(f0_embeddings)
        # Mel Spec embeddings
        mel_spec_embeddings = self._get_mel_spec_embeddings(x)
        # Concatenate audio and text embeddings
        logits_input = torch.cat((audio_embeddings, text_embeddings, f0_embeddings, mel_spec_embeddings), dim=-1) # [B,AF+TF]
        # MLP classification
        logits = self.mlp(logits_input).squeeze(-1)
        return logits