import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head scaled dot-product self-attention, implemented from scratch.
    softmax(Q K^T / sqrt(d_head)) V, computed in parallel for every head.
    """
    def __init__(self, emb_dim: int, n_heads: int, head_dim: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        inner_dim = n_heads * head_dim

        self.W_q = nn.Linear(emb_dim, inner_dim)
        self.W_k = nn.Linear(emb_dim, inner_dim)
        self.W_v = nn.Linear(emb_dim, inner_dim)
        self.W_o = nn.Linear(inner_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None):
        """
        @param x: batch_size x seq_len x emb_dim
        @param attention_mask: batch_size x seq_len, 1 for real tokens and 0 for padding
        Returns: (output of shape batch_size x seq_len x emb_dim,
                  attention weights of shape batch_size x n_heads x seq_len x seq_len)
        """
        B, L, _ = x.shape

        q = self.W_q(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        k = self.W_k(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / sqrt(self.head_dim)

        if attention_mask is not None:

            pad = attention_mask[:, None, None, :] == 0
            scores = scores.masked_fill(pad, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = self.dropout(attn) @ v
        out = out.transpose(1, 2).contiguous().view(B, L, self.n_heads * self.head_dim)
        return self.W_o(out), attn


class FeedForward(nn.Module):
    """Position-wise feed-forward network: Linear -> GELU -> Linear."""
    def __init__(self, emb_dim: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, feed_forward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feed_forward_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """
    One Transformer encoder block with pre-layer normalization and residual connections:
        x = x + Attention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))
    Pre-LN trains more stably from scratch than the original post-LN.
    """
    def __init__(self, emb_dim: int, n_heads: int, head_dim: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_dim)
        self.attention = MultiHeadSelfAttention(emb_dim, n_heads, head_dim, dropout)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.feed_forward = FeedForward(emb_dim, feed_forward_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None):
        attn_out, attn_weights = self.attention(self.norm1(x), attention_mask)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """
    Transformer encoder that maps token ids to one fixed-size vector per sequence.

    hidden_dim is used as the dimension of each attention head
    (with the default config: 4 heads x 32 = 128 = emb_dim).
    """
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int,
                 pooling_type: str = 'cls', vocab_size: int = 30522, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        assert pooling_type in ['cls', 'max', 'mean'], f'Unknown pooling type {pooling_type}'
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.pooling_type = pooling_type
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.dropout_p = dropout
        self.last_attentions = None  # is filled on every forward pass. used for attention map plots
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.token_embedding = nn.Embedding(self.vocab_size, self.emb_dim)

        self.position_embedding = nn.Embedding(self.max_len, self.emb_dim)
        self.embedding_dropout = nn.Dropout(self.dropout_p)

        self.layers = nn.ModuleList([
            EncoderLayer(self.emb_dim, self.n_heads, self.hidden_dim, self.feed_forward_dim, self.dropout_p)
            for _ in range(self.n_layers)
        ])


        self.final_norm = nn.LayerNorm(self.emb_dim)

    def pool(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension
        Returns: A pooled vector of shape batch_size x emb_dim
        """
        if attention_mask is None:
            attention_mask = torch.ones(x.shape[:2], device=x.device)
        mask = attention_mask.unsqueeze(-1).to(x.dtype)  # B x L x 1

        if self.pooling_type == 'cls':
        
            return x[:, 0]

        elif self.pooling_type == 'max':

            return x.masked_fill(mask == 0, float('-inf')).max(dim=1).values

        elif self.pooling_type == 'mean':

            return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Run a forward pass on the model
        @param x: batch_size x seq_len token ids
        @param attention_mask: batch_size x seq_len, 1 for real tokens and 0 for padding
        Returns: batch_size x emb_dim
        """
        B, L = x.shape
        assert L <= self.max_len, f'Sequence length {L} exceeds max_len {self.max_len}'
        positions = torch.arange(L, device=x.device).unsqueeze(0) 

        h = self.token_embedding(x) + self.position_embedding(positions)
        h = self.embedding_dropout(h)
        attentions = []
        


        for layer in self.layers:
            h, attn = layer(h, attention_mask)
            attentions.append(attn.detach())
    
        self.last_attentions = attentions

        h = self.final_norm(h)
        return self.pool(h, attention_mask)
