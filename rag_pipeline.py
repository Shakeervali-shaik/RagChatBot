"""
rag_pipeline.py
----------------
Orchestrates the full Retrieval-Augmented Generation workflow:

    documents -> chunks -> vector store -> retrieval -> LLM -> answer

This module has no Streamlit-specific code in it, so it could be reused
by a FastAPI backend or a test script without changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from document_loader import process_pdf, DocChunk
from vector_store import VectorStore
from llm_client import LLMClient, LLMError
from prompt import SYSTEM_PROMPT, build_user_prompt, FALLBACK_MESSAGE

# A similarity score below this (cosine similarity, 0-1 range roughly)
# is treated as "not relevant enough" so the bot can refuse gracefully
# even before calling the LLM.
MIN_RELEVANCE_SCORE = 0.15


@dataclass
class Source:
    document: str
    page: int
    snippet: str
    score: float


@dataclass
class RAGAnswer:
    answer: str
    sources: List[Source] = field(default_factory=list)
    grounded: bool = True


class RAGPipeline:
    def __init__(self, vector_store: VectorStore | None = None):
        self.vector_store = vector_store or VectorStore()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------
    def ingest_pdf(
        self,
        file_path: str,
        source_name: str,
        chunk_size: int = 900,
        chunk_overlap: int = 150,
    ) -> int:
        """Extracts, chunks, embeds, and adds one PDF to the vector store.
        Returns the number of chunks added."""
        chunks: List[DocChunk] = process_pdf(
            file_path,
            source_name=source_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if chunks:
            self.vector_store.add(chunks)
        return len(chunks)

    # ------------------------------------------------------------------
    # Question answering
    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        llm_client: LLMClient,
        top_k: int = 4,
    ) -> RAGAnswer:
        if not self.vector_store.is_ready():
            return RAGAnswer(
                answer="Please upload and process at least one PDF before asking questions.",
                sources=[],
                grounded=False,
            )

        results = self.vector_store.search(question, top_k=top_k)

        # Filter out weakly-relevant chunks so the LLM isn't handed
        # noise it might try to answer from anyway.
        relevant = [(chunk, score) for chunk, score in results if score >= MIN_RELEVANCE_SCORE]

        if not relevant:
            return RAGAnswer(answer=FALLBACK_MESSAGE, sources=[], grounded=False)

        context_blocks = [
            f"[Source: {chunk.source}, page {chunk.page}]\n{chunk.text}"
            for chunk, _ in relevant
        ]
        user_prompt = build_user_prompt(question, context_blocks)

        try:
            raw_answer = llm_client.generate(SYSTEM_PROMPT, user_prompt)
        except LLMError as exc:
            return RAGAnswer(
                answer=f"The language model could not be reached: {exc}",
                sources=[],
                grounded=False,
            )

        sources = [
            Source(
                document=chunk.source,
                page=chunk.page,
                snippet=chunk.text[:220].strip() + ("..." if len(chunk.text) > 220 else ""),
                score=round(score, 3),
            )
            for chunk, score in relevant
        ]

        grounded = FALLBACK_MESSAGE.lower() not in raw_answer.lower()

        return RAGAnswer(answer=raw_answer, sources=sources, grounded=grounded)
