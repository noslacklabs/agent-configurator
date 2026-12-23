from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings
from lfx.custom.validate import create_class

from agent_configurator.handoff.service import HandoffService, Settings, describe_flow
from tests.flow_builders import blocks, knowledge_agent_flow, run


class RecordingEmbeddings(Embeddings):
    def __init__(self, config_name: str):
        self.config_name = config_name
        self.document_batches: list[list[str]] = []
        self.query_texts: list[str] = []

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * 16
        for character in text.lower():
            if character.isalnum():
                vector[ord(character) % len(vector)] += 1.0
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_texts.append(text)
        return self._vector(text)


async def test_agent_calls_knowledge_search_and_returns_passages(configurator):
    graph, parts = knowledge_agent_flow(
        "demo_main",
        "Please call knowledge_search to find the return window.",
        "Returns are accepted within 30 days of delivery. Keep the receipt and contact support for a return label.",
    )
    await run(graph)

    message = parts["agent"]._agent_result
    assert "30 days" in message.text
    calls = [block for block in message.content_blocks if block.type == "tool_use"]
    assert len(calls) == 1
    assert calls[0].name == "knowledge_search"
    raw_output = calls[0].output
    passages = raw_output.get("content", []) if isinstance(raw_output, dict) else raw_output
    assert any("30 days" in passage for passage in passages)
    # The tool embeds its document once, then embeds only the query.
    assert [len(call["inputs"]) for call in configurator.app.state.embedding_calls] == [1, 1]


async def test_dynamically_loaded_classes_share_document_index(configurator):
    source_path = Path(__file__).resolve().parents[1] / "components" / "coworkai" / "knowledge_search.py"
    source = source_path.read_text(encoding="utf-8")
    first_class = create_class(source, "KnowledgeSearchComponent")
    second_class = create_class(source, "KnowledgeSearchComponent")
    model = RecordingEmbeddings("dynamic-shared-cache")
    documents = "The parcel return window is thirty days after delivery."

    first = first_class(_id="KnowledgeSearch-first")
    first.set(documents=documents, embedding_model=model, query="parcel return window")
    await first.retrieved_passages()

    second = second_class(_id="KnowledgeSearch-second")
    second.set(documents=documents, embedding_model=model, query="return after delivery")
    await second.retrieved_passages()

    assert len(model.document_batches) == 1
    assert model.query_texts == ["parcel return window", "return after delivery"]


async def test_passages_output_uses_its_own_query_even_with_same_component_id():
    block_type = blocks()["knowledge"]
    model = RecordingEmbeddings("same-block-id")
    documents = "Alpha product refund: alpha takes two days. Beta product refund: beta takes five days."
    first = block_type(_id="KnowledgeSearch-shared")
    first.set(
        documents=documents,
        embedding_model=model,
        query="alpha refunds",
        chunk_size=45,
        chunk_overlap=0,
        num_results=1,
    )
    second = block_type(_id="KnowledgeSearch-shared")
    second.set(
        documents=documents,
        embedding_model=model,
        query="beta refunds",
        chunk_size=45,
        chunk_overlap=0,
        num_results=1,
    )

    first_result = await first.retrieved_passages()
    second_result = await second.retrieved_passages()

    assert len(first_result.data["passages"]) == len(second_result.data["passages"]) == 1
    assert "alpha" in first_result.data["passages"][0].lower()
    assert "beta" not in first_result.data["passages"][0].lower()
    assert "beta" in second_result.data["passages"][0].lower()
    assert "alpha" not in second_result.data["passages"][0].lower()


async def test_changed_documents_chunk_settings_or_embedding_config_rebuild_index():
    block = blocks()["knowledge"]()
    first_model = RecordingEmbeddings("cache-config-one")
    second_model = RecordingEmbeddings("cache-config-two")
    block.set(
        documents="First support document has a short useful answer.",
        embedding_model=first_model,
        query="support answer",
        chunk_size=64,
        chunk_overlap=0,
    )
    await block.retrieved_passages()
    block.set(documents="Second support document has a different useful answer.")
    await block.retrieved_passages()
    block.set(chunk_size=32)
    await block.retrieved_passages()
    block.set(embedding_model=second_model)
    await block.retrieved_passages()

    assert [len(first_model.document_batches), len(second_model.document_batches)] == [3, 1]


async def test_embedding_model_without_config_name_does_not_use_index_cache():
    block = blocks()["knowledge"]()
    model = RecordingEmbeddings("")
    block.set(documents="A document without a stable model name.", embedding_model=model, query="document")

    await block.retrieved_passages()
    await block.retrieved_passages()

    assert len(model.document_batches) == 2


def test_handoff_marks_knowledge_tool_as_retrieval_context():
    flow = {
        "id": "rag-flow",
        "name": "RAG support",
        "data": {
            "nodes": [{"id": "KnowledgeSearch-1", "data": {"type": "KnowledgeSearchComponent", "node": {
                "template": {"tool_name": {"value": "support docs"}},
            }}}],
            "edges": [],
        },
    }
    described = describe_flow(flow)
    assert described["retrieval_tools"] == ["support_docs"]
    assert described["uses_coworkai_blocks"] is True
    assert HandoffService(Settings())._agent_config(described, None)["retrieval_tools"] == ["support_docs"]


async def test_missing_documents_and_embedding_model_fail_when_tool_is_built():
    block = blocks()["knowledge"]()
    block.set(embedding_model=RecordingEmbeddings("has-model"))
    with pytest.raises(ValueError, match="no documents"):
        await block.build_tool()

    block = blocks()["knowledge"]()
    block.set(documents="A support note.")
    with pytest.raises(ValueError, match="needs an embedding model"):
        await block.build_tool()


async def test_failed_embedding_call_has_clear_error():
    class BrokenEmbeddings(Embeddings):
        config_name = "broken-embedding-config"

        def embed_documents(self, texts):
            raise RuntimeError("embedding service unavailable")

        def embed_query(self, text):
            raise RuntimeError("embedding service unavailable")

    block = blocks()["knowledge"]()
    block.set(documents="A support note.", embedding_model=BrokenEmbeddings(), query="support")
    with pytest.raises(ValueError, match="could not embed the documents: embedding service unavailable"):
        await block.retrieved_passages()


async def test_missing_search_query_has_clear_error():
    block = blocks()["knowledge"]()
    block.set(documents="A support note.", embedding_model=RecordingEmbeddings("empty-query-config"))
    with pytest.raises(ValueError, match="needs a search query"):
        await block.retrieved_passages()


def test_search_query_is_visible_and_accepts_connected_messages():
    query = next(item for item in blocks()["knowledge"].inputs if item.name == "query")
    assert query.advanced is False
    assert "Message" in query.input_types

