"""Shared utilities for the JAX mini-LLM notebook project.

This module centralizes model construction, dataset loading, and text generation
helpers used by L3-L5.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import flax.nnx as nnx
import grain.python as grain
import jax
import jax.numpy as jnp
import tiktoken

DEFAULT_TOKENIZER = "gpt2"
END_OF_TEXT = "<|endoftext|>"


@dataclass(frozen=True)
class MiniGPTConfig:
    maxlen: int = 128
    vocab_size: int = 50_257
    embed_dim: int = 192
    num_heads: int = 6
    feed_forward_dim: int = 512
    num_transformer_blocks: int = 6
    rng_seed: int = 0


def causal_attention_mask(seq_len: int) -> jax.Array:
    """Build a lower-triangular causal mask."""
    return jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.float32))


class TokenAndPositionEmbedding(nnx.Module):
    def __init__(self, maxlen: int, vocab_size: int, embed_dim: int, *, rngs: nnx.Rngs):
        self.token_emb = nnx.Embed(vocab_size, embed_dim, rngs=rngs)
        self.pos_emb = nnx.Embed(maxlen, embed_dim, rngs=rngs)

    def __call__(self, token_ids: jax.Array) -> jax.Array:
        seq_len = token_ids.shape[1]
        positions = jnp.arange(seq_len)[None, :]
        return self.token_emb(token_ids) + self.pos_emb(positions)


class TransformerBlock(nnx.Module):
    """Pre-norm attention + MLP transformer block."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs,
        )
        self.norm2 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.ff_in = nnx.Linear(embed_dim, ff_dim, rngs=rngs)
        self.ff_out = nnx.Linear(ff_dim, embed_dim, rngs=rngs)

    def __call__(self, x: jax.Array, *, mask: jax.Array | None = None) -> jax.Array:
        attn_input = self.norm1(x)
        x = x + self.attention(attn_input, mask=mask)
        ff_input = self.norm2(x)
        x = x + self.ff_out(jax.nn.gelu(self.ff_in(ff_input)))
        return x


class MiniGPT(nnx.Module):
    """Small GPT-style autoregressive model used throughout the notebooks."""

    def __init__(
        self,
        maxlen: int = 128,
        vocab_size: int = 50_257,
        embed_dim: int = 192,
        num_heads: int = 6,
        feed_forward_dim: int = 512,
        num_transformer_blocks: int = 6,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        if rngs is None:
            rngs = nnx.Rngs(0)

        self.maxlen = maxlen
        self.vocab_size = vocab_size
        self.embedding = TokenAndPositionEmbedding(maxlen, vocab_size, embed_dim, rngs=rngs)
        self.transformer_blocks = nnx.List(
            [
                TransformerBlock(embed_dim, num_heads, feed_forward_dim, rngs=rngs)
                for _ in range(num_transformer_blocks)
            ]
        )
        self.output_norm = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.output_layer = nnx.Linear(embed_dim, vocab_size, use_bias=False, rngs=rngs)

    def __call__(self, token_ids: jax.Array) -> jax.Array:
        token_ids = token_ids.astype(jnp.int32)
        seq_len = token_ids.shape[1]
        mask = causal_attention_mask(seq_len)
        x = self.embedding(token_ids)
        for block in self.transformer_blocks:
            x = block(x, mask=mask)
        x = self.output_norm(x)
        return self.output_layer(x)


class StoryDataset:
    """Simple in-memory tokenized story dataset."""

    def __init__(self, stories: Sequence[str], maxlen: int, tokenizer: tiktoken.Encoding):
        self.stories = list(stories)
        self.maxlen = maxlen
        self.tokenizer = tokenizer
        self.end_token = tokenizer.encode(
            END_OF_TEXT, allowed_special={END_OF_TEXT}
        )[0]

    def __len__(self) -> int:
        return len(self.stories)

    def __getitem__(self, idx: int) -> list[int]:
        story = self.stories[idx]
        tokens = self.tokenizer.encode(story, allowed_special={END_OF_TEXT})

        if len(tokens) > self.maxlen:
            tokens = tokens[: self.maxlen]

        tokens.extend([0] * (self.maxlen - len(tokens)))
        return tokens


def load_stories_from_file(
    file_path: str | Path, max_stories: int | None = None, delimiter: str = END_OF_TEXT
) -> list[str]:
    """Load stories split by the TinyStories end-of-text delimiter."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {path.resolve()}. "
            f"Create or copy a file named '{path.name}' into the project directory."
        )

    data = path.read_text(encoding="utf-8", errors="replace")
    stories = [s.strip() for s in data.split(delimiter) if s.strip()]
    if max_stories is not None:
        stories = stories[:max_stories]
    return stories


def create_dataloader(
    stories: Sequence[str],
    tokenizer: tiktoken.Encoding,
    maxlen: int,
    batch_size: int,
    shuffle: bool = False,
    num_epochs: int = 1,
    seed: int = 42,
    worker_count: int = 0,
) -> tuple[grain.DataLoader, int]:
    """Create a Grain dataloader of padded token sequences."""
    dataset = StoryDataset(stories, maxlen, tokenizer)
    estimated_batches = len(dataset) // batch_size

    sampler = grain.IndexSampler(
        num_records=len(dataset),
        shuffle=shuffle,
        seed=seed,
        shard_options=grain.NoSharding(),
        num_epochs=num_epochs,
    )

    dataloader = grain.DataLoader(
        data_source=dataset,
        sampler=sampler,
        operations=[grain.Batch(batch_size=batch_size, drop_remainder=True)],
        worker_count=worker_count,
    )

    return dataloader, estimated_batches


def load_and_preprocess_data(
    file_path: str | Path,
    batch_size: int,
    maxlen: int,
    max_stories: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
    num_epochs: int = 1,
    worker_count: int = 0,
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> tuple[grain.DataLoader, int]:
    """Load stories, tokenize them, and return a Grain dataloader."""
    stories = load_stories_from_file(file_path=file_path, max_stories=max_stories)
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    return create_dataloader(
        stories=stories,
        tokenizer=tokenizer,
        maxlen=maxlen,
        batch_size=batch_size,
        shuffle=shuffle,
        num_epochs=num_epochs,
        seed=seed,
        worker_count=worker_count,
    )


def prepare_inputs_and_targets(batch: jax.Array, pad_token: int = 0) -> tuple[jax.Array, jax.Array]:
    """Convert a batch of token sequences to input/next-token target pairs."""
    tokens = jnp.asarray(batch, dtype=jnp.int32)
    if tokens.ndim != 2:
        raise ValueError(f"Expected 2D batch tensor, got shape {tokens.shape}")

    # Grain can return either [batch, seq] or [seq, batch] depending on pipeline.
    if tokens.shape[0] > tokens.shape[1]:
        tokens = tokens.T

    targets = jnp.concatenate(
        [tokens[:, 1:], jnp.full((tokens.shape[0], 1), pad_token, dtype=tokens.dtype)],
        axis=1,
    )
    return tokens, targets


def _top_k_filter(logits: jax.Array, top_k: int | None) -> jax.Array:
    if top_k is None or top_k <= 0 or top_k >= logits.shape[-1]:
        return logits

    top_vals, top_idx = jax.lax.top_k(logits, top_k)
    filtered = jnp.full_like(logits, -jnp.inf)
    return filtered.at[top_idx].set(top_vals)


def generate_text(
    model: MiniGPT,
    prompt: str,
    tokenizer: tiktoken.Encoding,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    top_k: int | None = 40,
    rng_seed: int = 0,
    stop_on_end: bool = True,
) -> str:
    """Autoregressively generate text from a prompt."""
    token_ids = tokenizer.encode(prompt, allowed_special={END_OF_TEXT})
    if not token_ids:
        token_ids = [0]

    end_token = tokenizer.encode(END_OF_TEXT, allowed_special={END_OF_TEXT})[0]
    rng = jax.random.PRNGKey(rng_seed)

    for _ in range(max_new_tokens):
        window = token_ids[-model.maxlen :]
        inputs = jnp.array([window], dtype=jnp.int32)
        next_token_logits = model(inputs)[0, -1]
        next_token_logits = _top_k_filter(next_token_logits, top_k=top_k)

        if temperature <= 0:
            next_token = int(jnp.argmax(next_token_logits))
        else:
            rng, step_rng = jax.random.split(rng)
            scaled_logits = next_token_logits / max(temperature, 1e-6)
            next_token = int(jax.random.categorical(step_rng, scaled_logits))

        token_ids.append(next_token)
        if stop_on_end and next_token == end_token:
            break

    return tokenizer.decode(token_ids)


def generate_story(
    model: MiniGPT,
    story_prompt: str,
    temperature: float = 0.8,
    max_new_tokens: int = 100,
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> str:
    """Notebook-friendly wrapper around `generate_text`."""
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    return generate_text(
        model=model,
        prompt=story_prompt,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )


__all__ = [
    "END_OF_TEXT",
    "MiniGPT",
    "MiniGPTConfig",
    "StoryDataset",
    "TokenAndPositionEmbedding",
    "TransformerBlock",
    "causal_attention_mask",
    "create_dataloader",
    "generate_story",
    "generate_text",
    "load_and_preprocess_data",
    "load_stories_from_file",
    "prepare_inputs_and_targets",
]
