"""GPT-style transformers over token rows (N, block): the architecture of Andrej Karpathy's nanoGPT (MIT licence,
github.com/karpathy/nanoGPT) with optional dropout, and a "zoo" model used only for fixtures, which in one graph uses every
transformer building block the device kernels support (docs/assumptions.md, "Transformers")."""
import math

import torch
import torch.nn.functional as F
from torch import nn


def _drop(p: float) -> nn.Module:
    """nanoGPT's dropout; none at all when p is 0, so the traced graph is exactly the dropout-free one."""
    return nn.Dropout(p) if p else nn.Identity()


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int, block: int, bias: bool, flash: bool, dropout: float = 0.0):
        super().__init__()
        self.c_attn, self.c_proj = nn.Linear(width, 3 * width, bias=bias), nn.Linear(width, width, bias=bias)
        self.heads, self.flash, self.dropout = heads, flash, dropout
        self.attn_dropout, self.resid_dropout = _drop(dropout), _drop(dropout)
        if not flash:  # nanoGPT's fallback path: an explicit causal mask kept as a buffer
            self.register_buffer("mask", torch.tril(torch.ones(block, block)).view(1, 1, block, block))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))  # (B, heads, T, C/heads)
        if self.flash:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            y = self.attn_dropout(F.softmax(att, dim=-1)) @ v
        return self.resid_dropout(self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C)))


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, block: int, bias: bool = True, flash: bool = False, act: nn.Module | None = None,
                 dropout: float = 0.0):
        super().__init__()
        self.ln_1, self.attn = nn.LayerNorm(width, bias=bias), _Attention(width, heads, block, bias, flash, dropout)
        self.ln_2, self.fc, self.proj = nn.LayerNorm(width, bias=bias), nn.Linear(width, 4 * width, bias=bias), nn.Linear(4 * width, width, bias=bias)
        self.act, self.mlp_dropout = act or nn.GELU(), _drop(dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp_dropout(self.proj(self.act(self.fc(self.ln_2(x)))))


class _GPT(nn.Module):
    def __init__(self, vocab: int, block: int, layers: int, heads: int, width: int, bias: bool, flash: bool,
                 dropout: float = 0.0):
        super().__init__()
        self.wte, self.wpe, self.drop = nn.Embedding(vocab, width), nn.Embedding(block, width), _drop(dropout)
        self.h = nn.ModuleList(_Block(width, heads, block, bias, flash, dropout=dropout) for _ in range(layers))
        self.ln_f, self.head = nn.LayerNorm(width, bias=bias), nn.Linear(width, vocab, bias=False)
        self.wte.weight = self.head.weight  # weight tying: the token embedding is the output layer's matrix
        self.apply(self._init)
        for name, p in self.named_parameters():  # nanoGPT's scaled init for the residual projections
            if name.endswith("c_proj.weight") or name.endswith(".proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        pos = torch.arange(0, idx.size(1), dtype=torch.long, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.h:
            x = block(x)
        return self.head(self.ln_f(x))


def gpt(seed: int = 0, vocab: int = 65, block: int = 64, layers: int = 4, heads: int = 4, width: int = 128,
        bias: bool = True, flash: bool = False, dropout: float = 0.0) -> nn.Module:
    """Input (B, block) int64 token ids, output (B, block, vocab) logits. The defaults are nanoGPT's "baby GPT".
    dropout: nanoGPT's, after the embeddings, on the attention weights and on each block's two outputs."""
    torch.manual_seed(seed)
    return _GPT(vocab, block, layers, heads, width, bias, flash, dropout)


def lm_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the next token at every position."""
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))


class _Zoo(nn.Module):
    def __init__(self, vocab=65, block=16, width=32, heads=2):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, width), nn.Embedding(block, width)
        self.manual = _Block(width, heads, block)                                    # mask buffer, exact GELU
        self.fused = _Block(width, heads, block, flash=True, act=nn.GELU(approximate="tanh"))  # F.scaled_dot_product_attention
        # torch's own layer: nn.MultiheadAttention (in-place ops), post-norm, ReLU, a bool mask buffer
        self.torch_layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True)
        self.register_buffer("blocked", torch.ones(block, block, dtype=torch.bool).triu(1))
        self.up, self.down = nn.Linear(width, 2 * width, bias=False), nn.Linear(2 * width, width)  # SiLU MLP, no bias
        self.ln_f, self.head = nn.LayerNorm(width), nn.Linear(width, vocab, bias=False)
        self.wte.weight = self.head.weight

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.size(1), device=idx.device))
        x = self.fused(self.manual(x))
        x = self.torch_layer(x, src_mask=self.blocked)
        x = x + self.down(F.silu(self.up(x)))
        return self.head(self.ln_f(x))


def transformer_zoo(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return _Zoo()
