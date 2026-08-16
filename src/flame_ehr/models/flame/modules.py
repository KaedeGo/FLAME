import torch
from einops import rearrange
from torch import nn


def _positive_int(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class LearnablePositionalEncoding(nn.Module):
    """Learnable temporal positions for FLAME's Transformer ablations."""

    def __init__(self, hidden_dim, dropout=0.1, max_len=350):
        super().__init__()
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        self.max_len = _positive_int(max_len, "max_len")
        self.dropout = nn.Dropout(p=dropout)
        self.embedding = nn.Parameter(torch.empty(1, self.max_len, self.hidden_dim))
        nn.init.uniform_(self.embedding, -0.1, 0.1)

    def forward(self, inputs):
        if inputs.ndim != 3 or inputs.shape[-1] != self.hidden_dim:
            raise ValueError(
                "inputs must have shape "
                f"[batch, time, {self.hidden_dim}], got {tuple(inputs.shape)}"
            )
        if inputs.shape[1] > self.max_len:
            raise ValueError(
                f"inputs contain {inputs.shape[1]} time steps; "
                f"max_len is {self.max_len}"
            )
        return self.dropout(inputs + self.embedding[:, : inputs.shape[1]])


class TemporalTransformerEncoder(nn.Module):
    """Value-stream encoder used only by FLAME architectural ablations."""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_layers,
        dropout=0.0,
        num_heads=8,
        max_len=350,
    ):
        super().__init__()
        self.input_dim = _positive_int(input_dim, "input_dim")
        self.hidden_dim = _positive_int(hidden_dim, "hidden_dim")
        num_layers = _positive_int(num_layers, "num_layers")
        num_heads = _positive_int(num_heads, "num_heads")
        if self.hidden_dim % num_heads:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by "
                f"num_heads ({num_heads})"
            )
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.position = LearnablePositionalEncoding(
            self.hidden_dim, dropout=dropout, max_len=max_len
        )
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=num_heads,
            batch_first=True,
            dropout=dropout,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, inputs):
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_dim:
            raise ValueError(
                "inputs must have shape "
                f"[batch, time, {self.input_dim}], got {tuple(inputs.shape)}"
            )
        return self.encoder(self.position(self.input_projection(inputs)))


class DSWEmbedding(nn.Module):
    def __init__(self, seg_len, d_model, seq_len, input_dim, learnable_pe=True):
        super().__init__()
        self.seg_len = _positive_int(seg_len, "seg_len")
        self.d_model = _positive_int(d_model, "d_model")
        self.seq_len = _positive_int(seq_len, "seq_len")
        self.input_dim = _positive_int(input_dim, "input_dim")
        if self.seq_len % self.seg_len:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be divisible by seg_len "
                f"({self.seg_len})"
            )

        self.linear = nn.Linear(self.seg_len, self.d_model)

        self.num_patch = self.seq_len // self.seg_len

        # Positional embeddings
        if learnable_pe:
            self.time_pe = nn.Parameter(
                torch.randn(1, 1, self.num_patch, self.d_model)
            )  # shape: [1, 1, num_patch, d_model]
            self.feat_pe = nn.Parameter(
                torch.randn(1, self.input_dim, 1, self.d_model)
            )  # shape: [1, input_dim, 1, d_model]
        else:
            self.register_buffer(
                "time_pe",
                self._build_sin_pe(self.num_patch, self.d_model)
                .unsqueeze(0)
                .unsqueeze(0),
            )
            self.register_buffer(
                "feat_pe",
                self._build_sin_pe(self.input_dim, self.d_model)
                .unsqueeze(0)
                .unsqueeze(2),
            )

    def _build_sin_pe(self, length, dim):
        pe = torch.zeros(length, dim)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        return pe

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, input_dim]
        Returns:
            patch embedding: [bs, input_dim, num_patch, d_model]
        """
        if x.ndim != 3:
            raise ValueError(
                "x must have shape "
                f"[batch, {self.seq_len}, {self.input_dim}], got {tuple(x.shape)}"
            )
        batch, ts_seq, ts_dim = x.shape
        if ts_seq != self.seq_len or ts_dim != self.input_dim:
            raise ValueError(
                "x must have shape "
                f"[batch, {self.seq_len}, {self.input_dim}], got {tuple(x.shape)}"
            )
        if not x.is_floating_point():
            x = x.to(dtype=self.linear.weight.dtype)

        # Patchify
        x_segment = rearrange(
            x, "b (seg_num seg_len) d -> (b d seg_num) seg_len", seg_len=self.seg_len
        )
        x_embed = self.linear(x_segment)  # [b * d * num_patch, d_model]
        x_embed = rearrange(
            x_embed, "(b d seg_num) d_model -> b d seg_num d_model", b=batch, d=ts_dim
        )

        # Add time and feature positional embeddings
        x_embed = (
            x_embed + self.time_pe + self.feat_pe
        )  # broadcasting over [b, d, num_patch, d_model]

        return x_embed  # shape: [bs, input_dim, num_patch, d_model]


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                        FeedForward(dim, mlp_dim, dropout=dropout),
                    ]
                )
            )

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)


class ViT(nn.Module):
    def __init__(
        self,
        dim,
        seg_num,
        ts_dim,
        depth=2,
        heads=8,
        dim_head=64,
        mlp_dim=512,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__()
        _positive_int(dim, "dim")
        _positive_int(seg_num, "seg_num")
        _positive_int(ts_dim, "ts_dim")
        self.num_patches = seg_num * ts_dim
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.to_latent = nn.Identity()

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("x must have shape [batch, features, patches, embedding]")
        _, ts_dim, seg_num, d_model = x.shape
        if ts_dim * seg_num != self.num_patches:
            raise ValueError(
                f"x contains {ts_dim * seg_num} patches; expected {self.num_patches}"
            )
        if d_model != self.pos_embedding.shape[-1]:
            raise ValueError(
                f"x embedding width is {d_model}; expected {self.pos_embedding.shape[-1]}"
            )
        if not x.is_floating_point():
            x = x.to(dtype=self.pos_embedding.dtype)
        x = rearrange(
            x, "b d t m -> b (d t) m"
        )  # flatten to patches: [bs, ts_dim * seg_num, dim]
        x += self.pos_embedding[:, : x.size(1)]  # positional embedding
        x = self.dropout(x)

        x = self.transformer(x)
        x = self.to_latent(x)
        return x  # [bs, N, dim]


class GatedFusion(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2), nn.Sigmoid()
        )
        self.fuse = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x1, x2):
        concat = torch.cat([x1, x2], dim=-1)
        gate = self.gate(concat)
        return self.fuse(concat * gate)


class CrossAttentionFusion(nn.Module):
    def __init__(
        self,
        in_ts_size,
        in_mask_size,
        shared_emb_dim=128,
        num_heads=8,
        dropout=0.0,
    ):
        super().__init__()
        self.in_ts_size = _positive_int(in_ts_size, "in_ts_size")
        self.in_mask_size = _positive_int(in_mask_size, "in_mask_size")
        self.shared_emb_dim = _positive_int(shared_emb_dim, "shared_emb_dim")
        self.num_heads = _positive_int(num_heads, "num_heads")
        if self.shared_emb_dim % self.num_heads:
            raise ValueError(
                f"shared_emb_dim ({self.shared_emb_dim}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        self.proj_ts = nn.Linear(self.in_ts_size, self.shared_emb_dim)
        self.proj_mask = nn.Linear(self.in_mask_size, self.shared_emb_dim)

        self.cross_attn_ts_to_mask = nn.MultiheadAttention(
            embed_dim=self.shared_emb_dim,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_mask_to_ts = nn.MultiheadAttention(
            embed_dim=self.shared_emb_dim,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ts_score_proj = nn.Linear(self.shared_emb_dim, 1)
        self.mask_score_proj = nn.Linear(self.shared_emb_dim, 1)

        self.fusion = GatedFusion(self.shared_emb_dim)

    @staticmethod
    def _attention_pool(tokens, score_projection):
        weights = torch.softmax(score_projection(tokens), dim=1)
        return torch.sum(tokens * weights, dim=1), weights

    def forward(self, ts_embs, mask_embs, return_attention_weights=False):
        """
        Args:
            ts_embs: [bs, N_ts, in_ts_size]
            mask_embs: [bs, N_mask, in_mask_size]
        Returns:
            fused_emb: [bs, out_dim]
        """
        if ts_embs.ndim != 3 or ts_embs.shape[-1] != self.in_ts_size:
            raise ValueError(
                "ts_embs must have shape "
                f"[batch, tokens, {self.in_ts_size}], got {tuple(ts_embs.shape)}"
            )
        if mask_embs.ndim != 3 or mask_embs.shape[-1] != self.in_mask_size:
            raise ValueError(
                "mask_embs must have shape "
                f"[batch, tokens, {self.in_mask_size}], got {tuple(mask_embs.shape)}"
            )
        if ts_embs.shape[0] != mask_embs.shape[0]:
            raise ValueError("ts_embs and mask_embs must have the same batch size")
        if ts_embs.shape[1] == 0 or mask_embs.shape[1] == 0:
            raise ValueError("ts_embs and mask_embs must contain at least one token")
        if not isinstance(return_attention_weights, bool):
            raise TypeError("return_attention_weights must be a boolean")

        # Project to shared space
        ts_proj = self.proj_ts(ts_embs)  # [bs, N_ts, shared_emb_dim]
        mask_proj = self.proj_mask(mask_embs)  # [bs, N_mask, shared_emb_dim]

        # TS attends to Mask
        ts_attended, _ = self.cross_attn_ts_to_mask(
            ts_proj, mask_proj, mask_proj
        )  # [bs, N_ts, shared_emb_dim]

        # Mask attends to TS
        mask_attended, _ = self.cross_attn_mask_to_ts(
            mask_proj, ts_proj, ts_proj
        )  # [bs, N_mask, shared_emb_dim]

        # Learn a normalized importance distribution over each token sequence.
        ts_summary, ts_weights = self._attention_pool(ts_attended, self.ts_score_proj)
        mask_summary, mask_weights = self._attention_pool(
            mask_attended, self.mask_score_proj
        )

        # Fuse with gating
        fused = self.fusion(ts_summary, mask_summary)  # [bs, out_dim]
        if return_attention_weights:
            return fused, {"ts": ts_weights, "mask": mask_weights}
        return fused


class TimeSeriesEncoder(nn.Module):
    def __init__(
        self,
        seq_len,
        feat_dim,
        seg_len=4,
        vit_dim=128,
        vit_depth=4,
        vit_heads=8,
        vit_dim_head=64,
        vit_mlp_dim=256,
        dropout=0.0,
        pe_learnable=True,
    ):
        super().__init__()
        self.seq_len = _positive_int(seq_len, "seq_len")
        self.feat_dim = _positive_int(feat_dim, "feat_dim")
        self.vit_dim = _positive_int(vit_dim, "vit_dim")
        vit_depth = _positive_int(vit_depth, "vit_depth")
        vit_heads = _positive_int(vit_heads, "vit_heads")
        vit_dim_head = _positive_int(vit_dim_head, "vit_dim_head")
        vit_mlp_dim = _positive_int(vit_mlp_dim, "vit_mlp_dim")
        self.dsw_embed = DSWEmbedding(
            seg_len=seg_len,
            d_model=self.vit_dim,
            seq_len=self.seq_len,
            input_dim=self.feat_dim,
            learnable_pe=pe_learnable,
        )

        self.vit = ViT(
            dim=self.vit_dim,
            seg_num=self.seq_len // seg_len,
            ts_dim=self.feat_dim,
            depth=vit_depth,
            heads=vit_heads,
            dim_head=vit_dim_head,
            mlp_dim=vit_mlp_dim,
            dropout=dropout,
            emb_dropout=dropout,
        )

    def forward(self, x):
        """
        Args:
            x: [batch, seq_len, feat_dim]
        Returns:
            ts_embedding: [bs, feat_dim * num_patch, vit_dim]
        """
        patch_embed = self.dsw_embed(x)  # [bs, feat_dim, num_patch, vit_dim]
        ts_embedding = self.vit(patch_embed)  # [bs, tokens, vit_dim]
        return ts_embedding


class MissingnessMaskEncoder(nn.Module):
    def __init__(
        self,
        seq_len,
        feat_dim,
        embed_dim=128,
        nhead=4,
        num_layers=4,
        use_cls_token=False,
        dropout=0.0,
    ):
        super().__init__()
        self.seq_len = _positive_int(seq_len, "seq_len")
        self.feat_dim = _positive_int(feat_dim, "feat_dim")
        self.embed_dim = _positive_int(embed_dim, "embed_dim")
        nhead = _positive_int(nhead, "nhead")
        num_layers = _positive_int(num_layers, "num_layers")
        if self.embed_dim % nhead:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by nhead ({nhead})"
            )
        self.use_cls_token = use_cls_token

        # Encode one token per time step.
        self.conv1d = nn.Conv1d(
            in_channels=self.feat_dim, out_channels=self.embed_dim, kernel_size=1
        )

        # Global mean over time.
        self.seq_fc = nn.Linear(self.feat_dim, self.embed_dim)

        # Global mean over features.
        self.feat_fc = nn.Linear(self.seq_len, self.embed_dim)

        # [CLS] token (optional)
        if self.use_cls_token:
            self.cls_token = nn.Parameter(torch.randn(1, 1, self.embed_dim))

        # Time tokens + two summary tokens (+ optional CLS token).
        self.pos_embedding = nn.Parameter(
            torch.randn(self.seq_len + 2 + int(use_cls_token), self.embed_dim)
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim, nhead=nhead, batch_first=True, dropout=dropout
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, mask):
        """
        Args:
            mask: [batch, seq_len, feat_dim] observation mask (0/1)
        Returns:
            encoded tokens: [batch, seq_len + 2, embed_dim]
        """
        if mask.ndim != 3 or tuple(mask.shape[1:]) != (
            self.seq_len,
            self.feat_dim,
        ):
            raise ValueError(
                "mask must have shape "
                f"[batch, {self.seq_len}, {self.feat_dim}], got {tuple(mask.shape)}"
            )
        bs = mask.size(0)
        mask = mask.to(dtype=self.conv1d.weight.dtype)

        # Global summaries along both axes.
        seq_mean = mask.mean(dim=1)
        feat_mean = mask.mean(dim=2)

        # Project to embedding space
        seq_embed = self.seq_fc(seq_mean).unsqueeze(1)  # [bs, 1, 128]
        feat_embed = self.feat_fc(feat_mean).unsqueeze(1)  # [bs, 1, 128]

        mask_embed = self.conv1d(mask.permute(0, 2, 1))
        mask_embed = mask_embed.permute(0, 2, 1)

        # [CLS] token
        tokens = [mask_embed, seq_embed, feat_embed]
        if self.use_cls_token:
            cls_token = self.cls_token.expand(bs, 1, -1)  # [bs, 1, 128]
            tokens = [cls_token] + tokens  # put cls at front

        # Stack all tokens: [bs, N, 128]
        all_tokens = torch.cat(tokens, dim=1)

        # Add positional embeddings
        pos_emb = self.pos_embedding[: all_tokens.size(1)].unsqueeze(0)  # [1, N, 128]
        all_tokens = all_tokens + pos_emb

        # Transformer encoding
        encoded = self.transformer(all_tokens)  # [bs, N, 128]
        return encoded[:, 1:, :] if self.use_cls_token else encoded
