"""A small in-memory document search tool for CoworkAI agents."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent_configurator.knowledge import extract_texts, search_documents
from agent_configurator.trace import slugify
from lfx.base.tools.component_tool import _build_output_async_function
from lfx.base.tools.constants import TOOL_OUTPUT_NAME
from lfx.custom.custom_component.component import Component
from lfx.io import HandleInput, IntInput, MessageTextInput, MultilineInput, Output, StrInput
from lfx.schema.data import Data


class SearchQuery(BaseModel):
    query: str = Field(description="The question or search phrase to find in the documents.")


class KnowledgeSearchComponent(Component):
    display_name = "Knowledge Search"
    description = "Search pasted or connected documents with a Configured Embeddings model."
    icon = "search"
    name = "KnowledgeSearch"

    inputs = [
        MultilineInput(name="documents", display_name="Documents", info="Paste the text to search.", value="", tool_mode=False),
        HandleInput(name="source_data", display_name="Connected Data", info="Optional Data output containing text or documents.", input_types=["Data", "DataFrame", "Message"]),
        HandleInput(name="embedding_model", display_name="Embedding Model", info="Connect a Configured Embeddings block.", input_types=["Embeddings"], required=True),
        MessageTextInput(name="query", display_name="Search Query", info="Connect a message or enter a question to search.", tool_mode=True),
        IntInput(name="chunk_size", display_name="Chunk Size", value=800, info="Characters per passage.", advanced=True),
        IntInput(name="chunk_overlap", display_name="Chunk Overlap", value=120, info="Characters shared between adjacent passages.", advanced=True),
        IntInput(name="num_results", display_name="Number of Results", value=4),
        StrInput(name="tool_name", display_name="Tool Name", value="knowledge_search", required=True),
        StrInput(name="tool_description", display_name="Tool Description", value="Search the provided support documents for relevant information.", required=True),
    ]

    outputs = [
        Output(name="tool", display_name="Tool", method="build_tool", types=["Tool"]),
        Output(name="passages", display_name="Retrieved Passages", method="retrieved_passages", types=["Data"]),
    ]

    def _documents(self) -> list[str]:
        values = extract_texts(self.documents) + extract_texts(self.source_data)
        if not values:
            raise ValueError("Knowledge Search has no documents. Paste text or connect a data source.")
        return values

    def _embedding_model(self) -> Embeddings:
        model = self.embedding_model
        if not isinstance(model, Embeddings):
            raise ValueError("Knowledge Search needs an embedding model. Connect a Configured Embeddings block.")
        return model

    async def _search(self, query: str) -> list[str]:
        query_text = " ".join(extract_texts(query)).strip()
        return await search_documents(
            self._documents(),
            self._embedding_model(),
            query_text,
            chunk_size=int(self.chunk_size or 800),
            chunk_overlap=int(self.chunk_overlap or 0),
            num_results=int(self.num_results or 4),
        )

    async def _run_tool(self) -> list[str]:
        result = await self._search(self.query)
        self.status = f"Retrieved {len(result)} passage(s)."
        return result

    async def retrieved_passages(self) -> Data:
        passages = await self._search(self.query)
        self.status = f"Retrieved {len(passages)} passage(s)."
        return Data(data={"passages": passages})

    async def build_tool(self) -> StructuredTool:
        self._documents()
        self._embedding_model()
        name = slugify(self.tool_name or "", fallback="knowledge_search")
        description = (self.tool_description or "Search the provided documents.").strip()
        return StructuredTool(
            name=name,
            description=description,
            coroutine=_build_output_async_function(self, self._run_tool, self.get_event_manager(), TOOL_OUTPUT_NAME),
            args_schema=SearchQuery,
            handle_tool_error=True,
            callbacks=self.get_langchain_callbacks(),
            tags=[name],
            metadata={"display_name": self.tool_name, "display_description": description, "source_id": self.get_id(), "coworkai_retrieval": True},
        )
