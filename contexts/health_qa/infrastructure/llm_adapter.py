"""OpenAI 兼容大模型基础设施适配器：实现 LLMPort，支持普通对话、JSON 输出与原生 Tool Calling。"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Iterator, List, Optional

from openai import OpenAI

from contexts.health_qa.domain.ports import (
    LLMToolTurnResult,
    LLMUnavailableError,
    ToolCallRequest,
)
from core.config import Settings, get_settings
from core.logging import logger


class OpenAILLMAdapter:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._client: Optional[OpenAI] = None
        if self.settings.llm_configured:
            self._client = OpenAI(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=1,  # 限制重试次数，避免上游异常导致接口长阻塞
            )

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        if not self._client:
            raise LLMUnavailableError("LLM API Key 未配置")
        model = self.settings.effective_fast_model if fast else self.settings.llm_model  # fast=True 走轻量模型（路由/核验），否则走主模型
        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("LLM 调用失败 (model=%s): %s", model, type(exc).__name__)
            raise LLMUnavailableError("LLM 服务暂时不可用") from exc  # 收口为领域异常，触发上层降级

    def chat_json(
        self,
        messages: List[Dict[str, Any]],
        *,
        fast: bool = True,
        max_tokens: int = 500,
    ) -> Dict[str, Any]:
        raw = self.chat(messages, fast=fast, temperature=0.0, max_tokens=max_tokens)
        cleaned = raw.strip()
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)  # 兼容模型外层带 Markdown 代码块的 JSON 输出
        if fence_match:
            cleaned = fence_match.group(1)
        else:
            brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if brace_match:
                cleaned = brace_match.group(0)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            logger.warning("LLM JSON 解析失败: %s", exc)
            raise LLMUnavailableError("LLM 结构化输出解析失败") from exc

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> LLMToolTurnResult:
        if not self._client:
            raise LLMUnavailableError("LLM API Key 未配置")
        model = self.settings.effective_fast_model if fast else self.settings.llm_model
        try:
            resp = self._client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            msg = resp.choices[0].message
            parsed_calls: List[ToolCallRequest] = []
            for tc in msg.tool_calls or []:
                raw_args = tc.function.arguments or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    args = {}
                parsed_calls.append(
                    ToolCallRequest(
                        id=str(tc.id),
                        name=str(tc.function.name),
                        arguments=args if isinstance(args, dict) else {},
                    )
                )
            return LLMToolTurnResult(
                content=(msg.content or "").strip(),
                tool_calls=parsed_calls,
            )
        except Exception as exc:
            logger.warning("LLM Tool Calling 调用失败 (model=%s): %s", model, type(exc).__name__)
            raise LLMUnavailableError("LLM 工具调用暂时不可用") from exc

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Iterator[str]:
        if not self._client:
            raise LLMUnavailableError("LLM API Key 未配置")
        model = self.settings.effective_fast_model if fast else self.settings.llm_model
        try:
            stream = self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    yield piece
        except Exception as exc:
            logger.warning("LLM 流式调用失败 (model=%s): %s", model, type(exc).__name__)
            raise LLMUnavailableError("LLM 流式服务暂时不可用") from exc

    def chat_with_tools_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        *,
        fast: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> LLMToolTurnResult:
        """支持流式吐字的 Tool Calling：工具调用轮静默收集参数，最终回答轮逐字实时回调 on_token。"""
        if not self._client:
            raise LLMUnavailableError("LLM API Key 未配置")
        model = self.settings.effective_fast_model if fast else self.settings.llm_model
        try:
            stream = self._client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            content_parts: List[str] = []
            tool_acc: Dict[int, Dict[str, Any]] = {}

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None)
                if piece:
                    content_parts.append(piece)
                    if on_token is not None and not tool_acc:  # 未触发工具调用时实时吐字给前端 SSE
                        on_token(piece)

                tc_deltas = getattr(delta, "tool_calls", None) or []
                for tc in tc_deltas:
                    idx = int(getattr(tc, "index", 0) or 0)
                    slot = tool_acc.setdefault(idx, {"id": "", "name": "", "args": []})  # 流式 tool_calls 按 index 分片到达，需增量拼接参数
                    if getattr(tc, "id", None):
                        slot["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            slot["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            slot["args"].append(fn.arguments)

            parsed_calls: List[ToolCallRequest] = []
            for idx in sorted(tool_acc.keys()):
                slot = tool_acc[idx]
                raw_args = "".join(slot["args"]) or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}
                parsed_calls.append(
                    ToolCallRequest(
                        id=str(slot["id"] or f"call_{idx}"),
                        name=str(slot["name"]),
                        arguments=args if isinstance(args, dict) else {},
                    )
                )

            return LLMToolTurnResult(
                content="".join(content_parts).strip(),
                tool_calls=parsed_calls,
            )
        except Exception as exc:
            logger.warning("LLM 流式 Tool Calling 失败 (model=%s): %s", model, type(exc).__name__)
            raise LLMUnavailableError("LLM 工具调用暂时不可用") from exc
