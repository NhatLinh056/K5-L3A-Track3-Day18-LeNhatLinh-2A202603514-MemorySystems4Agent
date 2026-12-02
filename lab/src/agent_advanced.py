from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    format_profile_markdown,
    is_recall_prompt,
    merge_profile_facts,
    parse_profile_markdown,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: within-session + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_keys: dict[str, list[str]] = {}
        self.langchain_agent = None

    def _thread_key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}::{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id, [])
        return sum(self.thread_tokens.get(k, 0) for k in keys)

    def prompt_token_usage(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id, [])
        return sum(self.thread_prompt_tokens.get(k, 0) for k in keys)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        keys = self._thread_keys.get(thread_id, [])
        return sum(self.compact_memory.compaction_count(k) for k in keys)

    def _persist_profile_updates(self, user_id: str, message: str) -> dict[str, str]:
        updates = extract_profile_updates(message)
        if not updates:
            return {}
        facts = parse_profile_markdown(self.profile_store.read_text(user_id))
        merge_profile_facts(facts, updates)
        self.profile_store.write_text(user_id, format_profile_markdown(user_id, facts))
        return updates

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = self._persist_profile_updates(user_id, message)
        key = self._thread_key(user_id, thread_id)
        self.compact_memory.append(key, "user", message)

        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[key] = self.thread_prompt_tokens.get(key, 0) + turn_prompt_tokens

        reply_text = self._offline_response(user_id, thread_id, message, has_updates=bool(updates))
        self.compact_memory.append(key, "assistant", reply_text)

        turn_agent_tokens = estimate_tokens(message) + estimate_tokens(reply_text)
        self.thread_tokens[key] = self.thread_tokens.get(key, 0) + turn_agent_tokens

        return {
            "response": reply_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(self._thread_key(user_id, thread_id))
        recent_tokens = sum(estimate_tokens(m["content"]) for m in ctx["messages"])  # type: ignore[index]
        return estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"])) + recent_tokens

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        *,
        has_updates: bool = False,
    ) -> str:
        persisted_facts = parse_profile_markdown(self.profile_store.read_text(user_id))
        if is_recall_prompt(message):
            combined_facts: dict[str, str] = {}
            ctx = self.compact_memory.context(self._thread_key(user_id, thread_id))
            for msg in ctx["messages"][:-1]:  # type: ignore[index]
                if msg.get("role") == "user":
                    merge_profile_facts(combined_facts, extract_profile_updates(msg.get("content", "")))
            # Persisted User.md is the authoritative source of truth.
            merge_profile_facts(combined_facts, persisted_facts)
            return answer_from_facts(
                combined_facts,
                message,
                empty_reply="Mình chưa thấy thông tin đó trong hồ sơ của bạn.",
            )
        if has_updates:
            return "Đã cập nhật hồ sơ."
        return "Đã ghi nhận trong phiên."

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError("Live mode is optional bonus only.")
