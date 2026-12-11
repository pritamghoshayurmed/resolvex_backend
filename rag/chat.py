from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import httpx

from core.config import Settings, get_settings
from rag.exceptions import LLMError
from rag.pipeline import RAGPipeline
from rag.schemas import ChatTurn, KnowledgeChatResponse, KnowledgeSearchHit


class BaseChatLLM(ABC):
    """Abstract interface for chat completion providers."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the backing LLM model."""

    @abstractmethod
    async def agenerate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Generate an assistant completion from chat messages."""


class OpenRouterChatClient(BaseChatLLM):
    """Async OpenRouter Chat Completions client via httpx."""

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        base_url: str | None = None,
        timeout: float = 45.0,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._api_key = (api_key if api_key is not None else cfg.openrouter_api_key).strip()
        self._model_id = (model_id if model_id is not None else cfg.llm_model_id).strip()
        self._base_url = (base_url if base_url is not None else cfg.openrouter_base_url).rstrip(
            "/"
        )
        self._timeout = timeout

        if not self._api_key:
            raise LLMError("OPENROUTER_API_KEY is not configured.")
        if not self._model_id:
            raise LLMError("LLM_MODEL_ID is not configured.")

    @property
    def model_id(self) -> str:
        return self._model_id

    async def agenerate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": "ResolveX RAG Studio",
        }
        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": list(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning": {"effort": "low"},
        }

        data = await self._post_completion(headers=headers, payload=payload)
        choice = self._first_choice(data)
        answer = self._extract_text(choice)

        if not answer and choice.get("finish_reason") == "length" and max_tokens < 4096:
            retry_payload = {**payload, "max_tokens": 4096}
            data = await self._post_completion(headers=headers, payload=retry_payload)
            choice = self._first_choice(data)
            answer = self._extract_text(choice)

        if not answer:
            finish_reason = choice.get("finish_reason") or "unknown"
            raise LLMError(
                f"OpenRouter returned an empty completion (finish_reason={finish_reason})."
            )
        return answer

    async def _post_completion(
        self,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter request failed: {exc}") from exc

        if response.status_code == 400 and "reasoning" in payload:
            fallback_payload = {k: v for k, v in payload.items() if k != "reasoning"}
            return await self._post_completion(headers=headers, payload=fallback_payload)

        if response.status_code >= 400:
            detail = response.text[:400]
            raise LLMError(
                f"OpenRouter returned HTTP {response.status_code}: {detail}"
            )

        try:
            return dict(response.json())
        except ValueError as exc:
            raise LLMError(f"Malformed OpenRouter JSON response: {exc}") from exc

    @staticmethod
    def _first_choice(data: dict[str, Any]) -> dict[str, Any]:
        try:
            choice = data["choices"][0]
            if not isinstance(choice, dict):
                raise TypeError("choice must be an object")
            return choice
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Malformed OpenRouter response: {exc}") from exc

    @staticmethod
    def _extract_text(choice: dict[str, Any]) -> str:
        message = choice.get("message")
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if isinstance(content, list):
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict)
            ]
            return "".join(parts).strip()
        return str(content or "").strip()


class RAGChatResponder:
    """Grounded RAG test-chat orchestrator combining RAGPipeline and OpenRouter."""

    _SYSTEM_PROMPT = (
        "You are ResolveX's Knowledge Base test assistant. Answer the user's question "
        "using ONLY the retrieved knowledge base excerpts below. "
        "Cite the source document titles or excerpt numbers like [1] when helpful. "
        "If the excerpts do not contain enough information to answer confidently, "
        "explicitly say that the knowledge base does not cover this yet."
    )

    def __init__(
        self,
        *,
        pipeline: RAGPipeline,
        llm: BaseChatLLM | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.pipeline = pipeline
        self._llm = llm
        self._settings = settings or get_settings()

    @property
    def llm(self) -> BaseChatLLM:
        if self._llm is None:
            self._llm = OpenRouterChatClient(settings=self._settings)
        return self._llm

    async def answer(
        self,
        *,
        query: str,
        org_id: str,
        kb_ids: Sequence[str],
        history: Sequence[ChatTurn] = (),
        top_k: int = 5,
        min_score: float = 0.2,
    ) -> KnowledgeChatResponse:
        hits = await self.pipeline.aretrieve(
            query=query,
            org_id=org_id,
            kb_ids=kb_ids,
            top_k=top_k,
            min_score=min_score,
        )

        if not hits:
            return KnowledgeChatResponse(
                answer=(
                    "I could not find relevant excerpts in your selected knowledge base(s) "
                    "for that question. Try uploading relevant documents or lowering the "
                    "minimum match threshold."
                ),
                model=self.llm.model_id if self._llm is not None else self._settings.llm_model_id,
                hits=[],
            )

        messages = self._build_messages(query=query, hits=hits, history=history)
        answer = await self.llm.agenerate(messages)
        return KnowledgeChatResponse(
            answer=answer,
            model=self.llm.model_id,
            hits=hits,
        )

    @classmethod
    def _build_messages(
        cls,
        *,
        query: str,
        hits: Sequence[KnowledgeSearchHit],
        history: Sequence[ChatTurn],
    ) -> list[dict[str, str]]:
        context_blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            score_pct = f"{round(hit.score * 100)}%" if hit.score is not None else "n/a"
            title = hit.title or "Untitled document"
            context_blocks.append(f"[{idx}] {title} (relevance: {score_pct})\n{hit.text}")

        system_content = (
            f"{cls._SYSTEM_PROMPT}\n\n"
            f"Retrieved Knowledge Context:\n" + "\n\n---\n\n".join(context_blocks)
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
        for turn in history[-8:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": query})
        return messages
