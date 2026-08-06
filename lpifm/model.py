from typing import Dict, Any, Tuple
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvProject(nn.Module):
    """Project concatenated IR+VI image to 3 channels for ImageNet backbones.

    Complexity is configurable via config:
      - num_layers (int, default=2): number of Conv-BN-Act blocks before final 1x1
      - hidden_channels (int, default=16): width of intermediate conv layers
      - activation (str, default='relu'): one of ['relu', 'gelu', 'silu']
      - use_bn (bool, default=True): whether to add BatchNorm2d after conv
      - dropout (float, default=0.0): Dropout2d probability after activation
      - depthwise (bool, default=False): use depthwise groups for k>1 convs
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        # Support new schema (model.backbone.conv_project) and old (model.conv_project)
        conv_config = config.get('conv_project')
        if conv_config is None and isinstance(config.get('backbone'), dict):
            conv_config = config['backbone'].get('conv_project')
        if conv_config is None:
            raise KeyError("conv_project configuration not found under model or model.backbone")
        in_channels = int(conv_config['in_channels'])
        out_channels = int(conv_config['out_channels'])
        k = int(conv_config.get('kernel_size', 3))
        s = int(conv_config.get('stride', 1))
        p = int(conv_config.get('padding', 1))

        num_layers = int(conv_config.get('num_layers', 2))
        hidden_channels = int(conv_config.get('hidden_channels', 16))
        use_bn = bool(conv_config.get('use_bn', True))
        dropout_p = float(conv_config.get('dropout', 0.0))
        depthwise = bool(conv_config.get('depthwise', False))

        act_name = str(conv_config.get('activation', 'relu')).lower()
        if act_name == 'gelu':
            act_layer: nn.Module = nn.GELU()
        elif act_name in ('silu', 'swish'):
            act_layer = nn.SiLU(inplace=True)
        else:
            act_layer = nn.ReLU(inplace=True)

        layers: list[nn.Module] = []

        if num_layers <= 1:
            # Minimal: direct 1x1 projection
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True))
        else:
            # First conv: in -> hidden
            groups = in_channels if (depthwise and k != 1) else 1
            layers.append(nn.Conv2d(in_channels, hidden_channels, kernel_size=k, stride=s, padding=p, groups=groups, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(hidden_channels))
            layers.append(act_layer)
            if dropout_p > 0.0:
                layers.append(nn.Dropout2d(dropout_p))

            # Middle convs: hidden -> hidden
            for _ in range(max(0, num_layers - 2)):
                groups_h = hidden_channels if (depthwise and k != 1) else 1
                layers.append(nn.Conv2d(hidden_channels, hidden_channels, kernel_size=k, stride=1, padding=p, groups=groups_h, bias=not use_bn))
                if use_bn:
                    layers.append(nn.BatchNorm2d(hidden_channels))
                layers.append(act_layer)
                if dropout_p > 0.0:
                    layers.append(nn.Dropout2d(dropout_p))

            # Final 1x1 projection to out_channels
            layers.append(nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True))

        self.proj = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class FeedForward(nn.Module):
    """Position-wise feed-forward network for 1D embeddings."""

    def __init__(self, embed_dim: int, config: Dict[str, Any]) -> None:
        super().__init__()
        # Unified under model.triple_perception; fallback to legacy model.feedforward
        tp_cfg = config.get('triple_perception', {})
        mlp_ratio = float(tp_cfg.get('mlp_ratio', config.get('feedforward', {}).get('mlp_ratio', 4.0)))
        dropout = float(tp_cfg.get('dropout', config.get('feedforward', {}).get('dropout', 0.0)))
        hidden_dim = int(embed_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TokenFFN(nn.Module):
    """Per-token feed-forward network for token dimension d."""

    def __init__(self, token_dim: int, config: Dict[str, Any]) -> None:
        super().__init__()
        # Unified under model.triple_perception; fallback to legacy model.token_ffn
        tp_cfg = config.get('triple_perception', {})
        mlp_ratio = float(tp_cfg.get('mlp_ratio', config.get('token_ffn', {}).get('mlp_ratio', 4.0)))
        dropout = float(tp_cfg.get('dropout', config.get('token_ffn', {}).get('dropout', 0.0)))
        hidden = int(token_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(token_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, token_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LearnableTokenizer(nn.Module):
    """Map (B, C) embedding to (B, S, d) tokens and back with learnable projections.

    Requires C == S * d.
    """

    def __init__(self, embed_dim: int, num_tokens: int, token_dim: int) -> None:
        super().__init__()
        assert embed_dim == num_tokens * token_dim
        self.embed_dim = embed_dim
        self.num_tokens = num_tokens
        self.token_dim = token_dim

        self.to_tokens = nn.Linear(embed_dim, num_tokens * token_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, token_dim))
        self.from_tokens = nn.Linear(num_tokens * token_dim, embed_dim)

    def tokenize(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        t = self.to_tokens(x).view(b, self.num_tokens, self.token_dim)
        return t + self.pos_embed

    def detokenize(self, t: torch.Tensor) -> torch.Tensor:
        b = t.shape[0]
        return self.from_tokens(t.view(b, self.num_tokens * self.token_dim))


class IntraPerception1D(nn.Module):
    """Intra-branch perception on three branches independently (context, A, B)."""

    def __init__(self, embed_dim: int, config: Dict[str, Any]) -> None:
        super().__init__()
        self.norm_c = nn.LayerNorm(embed_dim)
        self.norm_a = nn.LayerNorm(embed_dim)
        self.norm_b = nn.LayerNorm(embed_dim)
        self.ffn_c = FeedForward(embed_dim, config)
        self.ffn_a = FeedForward(embed_dim, config)
        self.ffn_b = FeedForward(embed_dim, config)

    def forward(
        self,
        c: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = c + self.ffn_c(self.norm_c(c))
        a = a + self.ffn_a(self.norm_a(a))
        b = b + self.ffn_b(self.norm_b(b))
        return c, a, b


class TriTokenCrossAttention(nn.Module):
    """Tri-directional cross-attention on token sequences (B, S, d) with gating."""

    def __init__(self, token_dim: int, config: Dict[str, Any]) -> None:
        super().__init__()
        # Unified under model.triple_perception; fallback to legacy model.cross_attention
        tp_cfg = config.get('triple_perception', {})
        num_heads = int(tp_cfg.get('num_heads', config.get('cross_attention', {}).get('num_heads', 8)))
        dropout = float(tp_cfg.get('dropout', config.get('cross_attention', {}).get('dropout', 0.0)))

        self.norm_q_c = nn.LayerNorm(token_dim)
        self.norm_q_a = nn.LayerNorm(token_dim)
        self.norm_q_b = nn.LayerNorm(token_dim)

        self.norm_k_c = nn.LayerNorm(token_dim)
        self.norm_k_a = nn.LayerNorm(token_dim)
        self.norm_k_b = nn.LayerNorm(token_dim)

        self.attn_c = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_a = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_b = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)

        self.gamma_c = nn.Parameter(torch.zeros(1))
        self.gamma_a = nn.Parameter(torch.zeros(1))
        self.gamma_b = nn.Parameter(torch.zeros(1))

        self.norm_o_c = nn.LayerNorm(token_dim)
        self.norm_o_a = nn.LayerNorm(token_dim)
        self.norm_o_b = nn.LayerNorm(token_dim)
        self.ffn_c = TokenFFN(token_dim, config)
        self.ffn_a = TokenFFN(token_dim, config)
        self.ffn_b = TokenFFN(token_dim, config)

    def forward(
        self,
        c_t: torch.Tensor,
        a_t: torch.Tensor,
        b_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_q = self.norm_q_c(c_t)
        a_q = self.norm_q_a(a_t)
        b_q = self.norm_q_b(b_t)

        ab_kv = torch.cat([self.norm_k_a(a_t), self.norm_k_b(b_t)], dim=1)
        cb_kv = torch.cat([self.norm_k_c(c_t), self.norm_k_b(b_t)], dim=1)
        ca_kv = torch.cat([self.norm_k_c(c_t), self.norm_k_a(a_t)], dim=1)

        c_new, _ = self.attn_c(c_q, ab_kv, ab_kv)
        a_new, _ = self.attn_a(a_q, cb_kv, cb_kv)
        b_new, _ = self.attn_b(b_q, ca_kv, ca_kv)

        c_t = c_t + self.gamma_c * c_new
        a_t = a_t + self.gamma_a * a_new
        b_t = b_t + self.gamma_b * b_new

        c_t = c_t + self.ffn_c(self.norm_o_c(c_t))
        a_t = a_t + self.ffn_a(self.norm_o_a(a_t))
        b_t = b_t + self.ffn_b(self.norm_o_b(b_t))
        return c_t, a_t, b_t


class TriPerceptionBlock(nn.Module):
    """Tokenized tri-branch perception: tokenize → tri cross-attn → detokenize with gating."""

    def __init__(self, embed_dim: int, config: Dict[str, Any]) -> None:
        super().__init__()
        # Unified under model.triple_perception; fallback to legacy model.tri_perception_block
        tp_cfg = config.get('triple_perception', {})
        block_cfg = config.get('tri_perception_block', {})
        num_tokens = int(tp_cfg.get('num_tokens', block_cfg.get('num_tokens', 8)))
        num_heads = int(tp_cfg.get('num_heads', block_cfg.get('num_heads', 8)))

        assert embed_dim % num_tokens == 0, "embed_dim must be divisible by num_tokens"
        token_dim = embed_dim // num_tokens
        assert token_dim % num_heads == 0, "token_dim must be divisible by num_heads"

        self.tokenizer = LearnableTokenizer(embed_dim, num_tokens, token_dim)
        self.tri_attn = TriTokenCrossAttention(token_dim, config)

        self.gamma_det_c = nn.Parameter(torch.zeros(1))
        self.gamma_det_a = nn.Parameter(torch.zeros(1))
        self.gamma_det_b = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        c: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_t = self.tokenizer.tokenize(c)
        a_t = self.tokenizer.tokenize(a)
        b_t = self.tokenizer.tokenize(b)

        c_t, a_t, b_t = self.tri_attn(c_t, a_t, b_t)

        c_new = self.tokenizer.detokenize(c_t)
        a_new = self.tokenizer.detokenize(a_t)
        b_new = self.tokenizer.detokenize(b_t)

        c = c + self.gamma_det_c * c_new
        a = a + self.gamma_det_a * a_new
        b = b + self.gamma_det_b * b_new
        return c, a, b


class TriplePerception(nn.Module):
    """Stack of tokenized TriPerceptionBlocks operating on (B, C) triplets."""

    def __init__(self, embed_dim: int, config: Dict[str, Any]) -> None:
        super().__init__()
        tp_config = config['triple_perception']
        chosen_tokens = self._select_num_tokens(embed_dim, tp_config['num_heads'], tp_config['num_tokens'])

        # Update config with chosen tokens for TriPerceptionBlock (deep copy to avoid side-effects)
        block_config = copy.deepcopy(config)
        if 'triple_perception' not in block_config:
            block_config['triple_perception'] = {}
        block_config['triple_perception']['num_tokens'] = chosen_tokens

        self.blocks = nn.ModuleList([
            TriPerceptionBlock(embed_dim, block_config)
            for _ in range(tp_config['depth'])
        ])

    @staticmethod
    def _select_num_tokens(embed_dim: int, num_heads: int, requested: int | None) -> int:
        if requested is not None:
            if embed_dim % requested == 0 and (embed_dim // requested) % num_heads == 0:
                return requested
            # If requested is invalid, fall through to auto selection
        preferred = [8, 16, 4, 12, 6, 10, 24, 20]
        for s in preferred:
            if s > 1 and embed_dim % s == 0 and (embed_dim // s) % num_heads == 0:
                return s
        # General search within a safe range
        for s in range(2, min(embed_dim, 64) + 1):
            if embed_dim % s == 0 and (embed_dim // s) % num_heads == 0:
                return s
        # Fallback: use num_heads if possible
        if embed_dim % num_heads == 0:
            return num_heads
        # Last resort: no tokenization beyond 2 tokens if possible
        for s in (2, 3):
            if embed_dim % s == 0 and (embed_dim // s) % num_heads == 0:
                return s
        raise ValueError(
            f"Cannot factor embed_dim={embed_dim} into tokens with token_dim divisible by num_heads={num_heads}"
        )

    def forward(
        self,
        c: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        for blk in self.blocks:
            c, a, b = blk(c, a, b)
        return c, a, b


def build_mlp_head(input_dim: int, output_dim: int, cfg: Dict[str, Any]) -> nn.Sequential:
    """Build an MLP projection head with configurable depth and width.

    Config keys:
      - num_layers (int, default=1): number of Linear blocks
      - hidden_dim (int, optional): width of hidden layers
      - hidden_ratio (float, default=1.0): if hidden_dim not set, use output_dim * ratio
      - dropout (float, default=0.0): dropout after each hidden layer
      - use_bn (bool, default=False): apply BatchNorm1d after Linear layers (except final)
      - activation (str, default='relu'): one of ['relu', 'gelu', 'silu']
    """
    num_layers = int(cfg.get('num_layers', 1))
    if num_layers <= 1:
        activation_name = str(cfg.get('activation', 'relu')).lower()
        if activation_name == 'gelu':
            act = nn.GELU()
        elif activation_name in ('silu', 'swish'):
            act = nn.SiLU(inplace=True)
        else:
            act = nn.ReLU(inplace=True)
        return nn.Sequential(
            nn.Linear(input_dim, output_dim),
            act,
        )

    hidden_dim = int(cfg.get('hidden_dim', int(round(output_dim * float(cfg.get('hidden_ratio', 1.0))))))
    dropout = float(cfg.get('dropout', 0.0))
    use_bn = bool(cfg.get('use_bn', False))
    activation_name = str(cfg.get('activation', 'relu')).lower()
    if activation_name == 'gelu':
        activation = nn.GELU()
    elif activation_name in ('silu', 'swish'):
        activation = nn.SiLU(inplace=True)
    else:
        activation = nn.ReLU(inplace=True)

    layers: list[nn.Module] = []
    in_dim = input_dim
    # First layer
    layers.append(nn.Linear(in_dim, hidden_dim))
    if use_bn:
        layers.append(nn.BatchNorm1d(hidden_dim))
    layers.append(activation)
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))

    # Middle hidden layers
    for _ in range(max(0, num_layers - 2)):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(activation)
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))

    # Final layer to output_dim
    layers.append(nn.Linear(hidden_dim, output_dim))
    layers.append(activation)

    return nn.Sequential(*layers)


def build_mlp_score(input_dim: int, hidden_dim: int, output_dim: int, cfg: Dict[str, Any]) -> nn.Sequential:
    """Build a scorer MLP with configurable depth/width.

    Config keys:
      - num_layers (int, default=2): number of Linear blocks (>=1)
      - dropout (float, default=0.0): dropout after each hidden layer
      - use_bn (bool, default=False): BatchNorm1d after hidden Linear layers
      - activation (str, default='relu'): 'relu' | 'gelu' | 'silu'
      - final_activation (bool, default=False): apply activation after final layer
    """
    num_layers = int(cfg.get('num_layers', 2))
    dropout = float(cfg.get('dropout', 0.0))
    use_bn = bool(cfg.get('use_bn', False))
    activation_name = str(cfg.get('activation', 'relu')).lower()
    if activation_name == 'gelu':
        activation = nn.GELU()
    elif activation_name in ('silu', 'swish'):
        activation = nn.SiLU(inplace=True)
    else:
        activation = nn.ReLU(inplace=True)
    final_activation = bool(cfg.get('final_activation', False))

    # Single-layer scorer
    if num_layers <= 1:
        layers: list[nn.Module] = [nn.Linear(input_dim, output_dim)]
        if final_activation:
            layers.append(activation)
        return nn.Sequential(*layers)

    layers: list[nn.Module] = []
    in_dim = input_dim
    # First layer to hidden_dim
    layers.append(nn.Linear(in_dim, hidden_dim))
    if use_bn:
        layers.append(nn.BatchNorm1d(hidden_dim))
    layers.append(activation)
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))

    # Middle hidden layers (hidden -> hidden)
    for _ in range(max(0, num_layers - 2)):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(activation)
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))

    # Final projection to output
    layers.append(nn.Linear(hidden_dim, output_dim))
    if final_activation:
        layers.append(activation)
    return nn.Sequential(*layers)

class LPIFM(nn.Module):
    """Shared-encoder model that compares two fusion results (a, b) given IR+VI context.

    Input tensors:
    - ir: (B, 3, H, W)
    - vi: (B, 3, H, W)
    - a: (B, 3, H, W)
    - b: (B, 3, H, W)

    Output:
    - logits: (B, 3) where classes are [a_better, b_better, tie]
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        from lpifm.backbones import build_backbone, available_backbones

        model_config = config['model']
        backbone_cfg = model_config.get('backbone')
        if isinstance(backbone_cfg, dict):
            backbone = str(backbone_cfg.get('name', 'resnet18'))
            pretrained = bool(backbone_cfg.get('pretrained', model_config.get('pretrained', True)))
        else:
            backbone = str(backbone_cfg)
            pretrained = bool(model_config.get('pretrained', True))
        tp_cfg = model_config.get('triple_perception', {})
        embed_dim = int(tp_cfg.get('embed_dim', model_config.get('embed_dim', 512)))

        # Context projector to 3 channels
        self.context_proj = ConvProject(model_config)

        # Encoder backbone (shared for context and candidates)
        bb_params = backbone_cfg.get('params', {}) if isinstance(backbone_cfg, dict) else {}
        try:
            encoder, feature_dim = build_backbone(backbone, pretrained=pretrained, **bb_params)
        except KeyError as e:
            # Backbone not registered - show available backbones
            avail = ", ".join(available_backbones())
            raise ValueError(f"Unsupported backbone: {backbone}. Available: {avail}") from e
        except Exception as e:
            # Other errors (network issues, model loading failures, etc.) - preserve original error
            # For timm backbones, include model_name in error message if available
            if backbone.lower() == 'timm' and isinstance(bb_params, dict):
                model_name = bb_params.get('model_name', 'unknown')
                raise RuntimeError(f"Failed to load timm backbone '{model_name}': {str(e)}") from e
            raise RuntimeError(f"Failed to load backbone '{backbone}': {str(e)}") from e
        self.encoder = encoder

        # Projection heads (configurable complexity)
        heads_cfg_all = model_config.get('heads', {}) or {}

        # Resolve defaults and (optional) per-head overrides
        default_head_cfg = heads_cfg_all.get('default', heads_cfg_all) or {}
        context_over = heads_cfg_all.get('context') or heads_cfg_all.get('context_head') or {}
        candidate_over = heads_cfg_all.get('candidate') or heads_cfg_all.get('candidate_head') or {}

        context_cfg = dict(default_head_cfg)
        context_cfg.update(context_over)
        candidate_cfg = dict(default_head_cfg)
        candidate_cfg.update(candidate_over)

        self.context_head = build_mlp_head(feature_dim, embed_dim, context_cfg)
        self.candidate_head = build_mlp_head(feature_dim, embed_dim, candidate_cfg)

        # Triple-branch perception on embeddings before concatenation
        self.triple_perception = TriplePerception(embed_dim, model_config)

        # Pairwise scoring head: produces a scalar quality score given [context, candidate]
        score_cfg_all = model_config.get('score_head', {}) or {}
        if score_cfg_all:
            # Resolve hidden dimension from config (prefer explicit hidden_dim, else hidden_ratio * embed_dim)
            hidden_dim = int(score_cfg_all.get('hidden_dim', int(round(embed_dim * float(score_cfg_all.get('hidden_ratio', 1.0))))))
            self.score_head = build_mlp_score(embed_dim * 2, hidden_dim, 1, score_cfg_all)
        else:
            # Backward-compatible default (uses triple_perception.dropout)
            scorer_dropout = float(tp_cfg.get('dropout', 0.0))
            self.score_head = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=scorer_dropout),
                nn.Linear(embed_dim, 1),
            )

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, ir: torch.Tensor, vi: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Build context: concatenate IR and VI along channels and project to 3ch
        context_6 = torch.cat([ir, vi], dim=1)
        context = self.context_proj(context_6)

        c_feat = self.encode_image(context)
        a_feat = self.encode_image(a)
        b_feat = self.encode_image(b)

        c_emb = self.context_head(c_feat)
        a_emb = self.candidate_head(a_feat)
        b_emb = self.candidate_head(b_feat)

        # Intra- and inter-method perception on (B, 512) x 3
        c_emb, a_emb, b_emb = self.triple_perception(c_emb, a_emb, b_emb)

        # Compute scalar scores for each candidate conditioned on context
        sa = self.score_head(torch.cat([c_emb, a_emb], dim=1))  # (B,1)
        sb = self.score_head(torch.cat([c_emb, b_emb], dim=1))  # (B,1)
        d = sa - sb  # (B,1) score gap
        return d


def compute_loss(
    d: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin_m: float = 1.0,
    tie_band_tau: float = 0.3,
    pref_temperature_T: float = 1.0,
    margin_weight: float = 0.5,
    tie_weight: float = 1.0,
    class_weights: Tuple[float, float, float] | None = None,
    label_smoothing: float | None = None,
) -> torch.Tensor:
    """Tie-aware pairwise loss on score gap d = s(a) - s(b).

    labels: 0 (a better), 1 (b better), 2 (tie)
    """

    # Flatten d to (B,)
    if d.dim() == 2 and d.size(1) == 1:
        d = d.squeeze(1)
    elif d.dim() > 1:
        d = d.view(d.size(0), -1)[:, 0]

    # Map labels to y in {+1, -1, 0}
    y = torch.where(labels == 0, torch.tensor(1, device=d.device, dtype=torch.long),
        torch.where(labels == 1, torch.tensor(-1, device=d.device, dtype=torch.long), torch.tensor(0, device=d.device, dtype=torch.long)))

    d = d.to(torch.float32)

    # Preference term (only for decisive labels)
    mask_dec = (y != 0)
    y_float = y.to(d.dtype)
    pref = F.softplus(-y_float * d / max(1e-8, float(pref_temperature_T)))
    pref = torch.where(mask_dec, pref, torch.zeros_like(pref))

    # Margin penalties
    # For y=+1: enforce d >= m ; y=-1: enforce d <= -m
    pen_pos = F.relu(float(margin_m) - d)
    pen_neg = F.relu(float(margin_m) + d)
    dec_margin = torch.where(y == 1, pen_pos, torch.where(y == -1, pen_neg, torch.zeros_like(d)))

    # Tie band: enforce |d| <= tau for y=0
    tie_band = F.relu(d.abs() - float(tie_band_tau))
    tie_band = torch.where(y == 0, tie_band, torch.zeros_like(tie_band))

    # Optional per-class weighting
    if class_weights is not None:
        w_map = {
            0: float(class_weights[0]),
            1: float(class_weights[1]),
            2: float(class_weights[2]),
        }
        w = labels.detach().clone().to(dtype=d.dtype)
        w = torch.where(labels == 0, torch.full_like(w, w_map[0], dtype=d.dtype), w)
        w = torch.where(labels == 1, torch.full_like(w, w_map[1], dtype=d.dtype), w)
        w = torch.where(labels == 2, torch.full_like(w, w_map[2], dtype=d.dtype), w)

        # Apply weights to each component and compute weighted means
        # preference for decisive labels only
        pref_w = (pref * w)
        w_pref = (w * mask_dec.to(w.dtype)).sum()
        pref_mean = pref_w.sum() / (w_pref + 1e-8) if w_pref > 0 else pref.mean()

        dec_w = (dec_margin * w)
        w_dec = (w * (labels != 2).to(w.dtype)).sum()
        dec_mean = dec_w.sum() / (w_dec + 1e-8) if w_dec > 0 else dec_margin.mean()

        tie_w = (tie_band * w)
        w_tie = (w * (labels == 2).to(w.dtype)).sum()
        tie_mean = tie_w.sum() / (w_tie + 1e-8) if w_tie > 0 else tie_band.mean()

        loss = pref_mean
        if float(margin_weight) != 0.0:
            loss = loss + float(margin_weight) * dec_mean
        if float(tie_weight) != 0.0:
            loss = loss + float(tie_weight) * tie_mean
    else:
        # Unweighted means
        loss = pref.mean()
        if float(margin_weight) != 0.0:
            loss = loss + float(margin_weight) * dec_margin.mean()
        if float(tie_weight) != 0.0:
            loss = loss + float(tie_weight) * tie_band.mean()
    return loss


