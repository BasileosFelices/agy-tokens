"""Optional stdlib client for the local Antigravity `ConversationService` API."""

import http.client
import json
import os
from dataclasses import dataclass
from http import HTTPStatus
from typing import Self

from agy_tokens.transcript import clean_prompt_preview


@dataclass(frozen=True, slots=True)
class ApiConversationMeta:
    """Conversation metadata fetched from the local Antigravity language server."""

    conversation_id: str
    root_conversation_id: str
    parent_conversation_id: str | None
    project_id: str | None
    title: str | None
    title_source: str | None
    create_time: str | None
    update_time: str | None


class ConversationApiClient:
    """Thin HTTP+JSON client using `ANTIGRAVITY_LS_ADDRESS` and `ANTIGRAVITY_CSRF_TOKEN`."""

    def __init__(self, address: str, csrf_token: str, *, timeout: float = 2.0) -> None:
        self._address = address.strip()
        self._csrf_token = csrf_token.strip()
        self._timeout = timeout

    @classmethod
    def from_env(cls, *, timeout: float = 2.0) -> Self | None:
        """Create a client when Antigravity LS env vars are present, otherwise return `None`."""
        address = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf_token = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        if not address or not csrf_token:
            return None
        return cls(address=address, csrf_token=csrf_token, timeout=timeout)

    def _post(self, method: str, payload: dict[str, object]) -> dict[str, object] | None:
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self._address, timeout=self._timeout)
            body = json.dumps(payload).encode("utf-8")
            conn.request(
                "POST",
                f"/product.v1.ConversationService/{method}",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Connect-Protocol-Version": "1",
                    "x-antigravity-csrf-token": self._csrf_token,
                },
            )
            response = conn.getresponse()
            raw = response.read()
            if response.status != HTTPStatus.OK:
                return None
            parsed = json.loads(raw.decode("utf-8"))
        except (OSError, http.client.HTTPException, ValueError):
            return None
        else:
            return parsed if isinstance(parsed, dict) else None
        finally:
            if conn is not None:
                conn.close()

    def get_conversation(self, conversation_id: str) -> ApiConversationMeta | None:
        """Fetch metadata for a single conversation (including subagents)."""
        data = self._post("GetConversation", {"conversationId": conversation_id})
        if data is None:
            return None
        # GetConversation returns the Conversation object directly at top level
        # (fall back to nested `conversation` if a future version wraps it).
        nested = data.get("conversation")
        conv_obj = nested if isinstance(nested, dict) else data
        return _parse_conversation_object(conv_obj)

    def list_conversations(self, *, include_archived: bool = True) -> dict[str, ApiConversationMeta]:
        """List all top-level conversations across pages."""
        results: dict[str, ApiConversationMeta] = {}
        page_token = ""
        while True:
            body: dict[str, object] = {"pageSize": 100, "includeArchived": include_archived}
            if page_token:
                body["pageToken"] = page_token
            data = self._post("ListConversations", body)
            if data is None:
                break
            convs = data.get("conversations")
            if not isinstance(convs, list) or not convs:
                break
            for item in convs:
                if not isinstance(item, dict):
                    continue
                parsed = _parse_conversation_object(item)
                if parsed is not None:
                    results[parsed.conversation_id] = parsed
            next_token = data.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token:
                break
            page_token = next_token
        return results


def _non_empty_str(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _as_dict(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _parse_conversation_object(obj: dict[str, object]) -> ApiConversationMeta | None:
    conv_id = _non_empty_str(obj.get("id"))
    if conv_id is None:
        return None

    metadata = _as_dict(obj.get("metadata"))
    annotations = _as_dict(obj.get("annotations"))
    state = _as_dict(obj.get("state"))

    parent_id = _non_empty_str(metadata.get("parentConversationId"))
    root_id = _non_empty_str(metadata.get("rootConversationId")) or parent_id or conv_id
    project_id = _non_empty_str(metadata.get("projectId"))

    raw_title = _non_empty_str(annotations.get("title"))
    raw_summary = _non_empty_str(state.get("summary"))

    title: str | None = None
    title_source: str | None = None
    if raw_title is not None:
        title = raw_title
        title_source = "api_title"
    elif raw_summary is not None:
        title = clean_prompt_preview(raw_summary)
        title_source = "api_summary" if title else None

    return ApiConversationMeta(
        conversation_id=conv_id,
        root_conversation_id=root_id,
        parent_conversation_id=parent_id,
        project_id=project_id,
        title=title,
        title_source=title_source,
        create_time=_non_empty_str(metadata.get("createTime")),
        update_time=_non_empty_str(state.get("updateTime")),
    )
