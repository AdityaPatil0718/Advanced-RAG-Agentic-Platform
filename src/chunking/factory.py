from __future__ import annotations

from src.chunking.fixed_size import FixedSizeChunker
from src.chunking.hierarchical import HierarchicalChunker
from src.chunking.paragraph import ParagraphChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.semantic import SemanticChunker
from src.chunking.structure_aware import StructureAwareChunker
from src.config.app_config import ChunkingConfig
from src.core.errors import ConfigurationError
from src.core.interfaces import Chunker, Embedder


def build_chunker(config: ChunkingConfig, embedder: Embedder | None = None) -> Chunker:
    s = config.strategy
    if s == "fixed_size":
        return FixedSizeChunker(config.chunk_size, config.overlap)
    if s == "structure_aware":
        return StructureAwareChunker(
            config.max_chunk_tokens, config.min_chunk_tokens, config.heading_font_ratio
        )
    if s == "semantic":
        if embedder is None:
            raise ConfigurationError("Semantic chunking requires an embedder")
        return SemanticChunker(
            embedder.embed_batch,
            similarity_threshold=config.similarity_threshold,
            min_tokens=config.semantic_min_tokens,
            max_tokens=config.semantic_max_tokens,
        )
    if s == "recursive":
        return RecursiveChunker(config.chunk_size, config.overlap)
    if s == "hierarchical":
        return HierarchicalChunker()
    if s == "paragraph":
        return ParagraphChunker(config.chunk_size, config.overlap)
    raise ConfigurationError(f"Unknown chunking strategy: {s}")
