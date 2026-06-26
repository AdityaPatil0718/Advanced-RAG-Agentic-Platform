from __future__ import annotations

import tiktoken

from src.core.interfaces import Chunker
from src.core.models import Chunk, Document


class HierarchicalChunker(Chunker):
    """Two-level hierarchy: parent chunks (~1024 tokens) + child chunks (~256 tokens).

    Parents capture broad context; children enable precise retrieval.
    Metadata links children to their parent for context reconstruction.
    """

    PARENT_SIZE = 1024
    CHILD_SIZE = 256
    OVERLAP = 50

    def __init__(self, parent_size: int = 1024, child_size: int = 256, overlap: int = 50):
        self.parent_size = parent_size
        self.child_size = child_size
        self.overlap = overlap
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def chunk(self, document: Document) -> list[Chunk]:
        from src.chunking.semantic import SemanticChunker

        parent_chunker = SemanticChunker(self.parent_size, self.overlap)
        child_chunker = SemanticChunker(self.child_size, self.overlap)

        parent_chunks = parent_chunker.chunk(document)

        all_chunks: list[Chunk] = []
        for parent in parent_chunks:
            all_chunks.append(parent)

            children = child_chunker._chunk_page_text(
                parent.text, document.id, parent.page_num, parent.source
            )
            for child in children:
                child.metadata["parent_id"] = parent.id
                child.metadata["parent_preview"] = parent.text_preview
                child.metadata["hierarchy_level"] = "child"
            all_chunks.extend(children)

            parent.metadata["hierarchy_level"] = "parent"
            parent.metadata["child_count"] = len(children)

        for i, c in enumerate(all_chunks):
            c.chunk_index = i
        return all_chunks

    def chunk_batch(self, documents: list[Document]) -> list[list[Chunk]]:
        return [self.chunk(doc) for doc in documents]

    @staticmethod
    def build_hierarchical_context(
        retrieved_children: list[Chunk], parent_map: dict[str, Chunk]
    ) -> str:
        seen_parents: set[str] = set()
        parts: list[str] = []

        for child in retrieved_children:
            parent_id = child.metadata.get("parent_id", "")
            if parent_id and parent_id not in seen_parents:
                parent = parent_map.get(parent_id)
                if parent:
                    parts.append(f"[Section Context]:\n{parent.text}")
                    seen_parents.add(parent_id)
            parts.append(f"[Detail from Page {child.page_num}]:\n{child.text}")

        return "\n\n---\n\n".join(parts)
