"""Conversation storage with owner isolation.

Rules:
  - A conversation belongs to one principal AND the team that principal had when it started.
  - Any other principal, or the same principal under a different team, gets the generic
    not-found error (so existence is not revealed).
  - History is conversational text only. It is never consulted for identity or permissions,
    and retrieval is re-run with the current AuthContext on every turn.
  - Revocation needs no special handling here: every request authenticates first, so a
    revoked key never reaches this store.
"""

import re
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from src.assistant.model import Message
from src.security.context import AuthContext
from src.security.errors import InvalidRequestError, ResourceNotFoundError
from src.security.policy import Team

_CONVERSATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
MAX_MESSAGES_PER_CONVERSATION = 50
MAX_CONVERSATIONS = 10_000


@dataclass
class _Conversation:
    principal_id: str
    team: Team
    messages: list[Message] = field(default_factory=list)


class ConversationStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()

    def create(self, context: AuthContext) -> str:
        conversation_id = secrets.token_urlsafe(24)
        with self._lock:
            self._conversations[conversation_id] = _Conversation(context.principal_id, context.team)
            while len(self._conversations) > MAX_CONVERSATIONS:
                self._conversations.popitem(last=False)
        return conversation_id

    def _owned(self, context: AuthContext, conversation_id: object) -> _Conversation:
        if not isinstance(conversation_id, str) or not _CONVERSATION_ID_PATTERN.match(
            conversation_id
        ):
            raise InvalidRequestError("invalid_conversation_id")
        conversation = self._conversations.get(conversation_id)
        if (
            conversation is None
            or conversation.principal_id != context.principal_id
            or conversation.team != context.team
        ):
            raise ResourceNotFoundError("conversation_unavailable")
        return conversation

    def history(self, context: AuthContext, conversation_id: object) -> tuple[Message, ...]:
        with self._lock:
            return tuple(self._owned(context, conversation_id).messages)

    def append(
        self, context: AuthContext, conversation_id: str, user_text: str, assistant_text: str
    ) -> None:
        with self._lock:
            conversation = self._owned(context, conversation_id)
            conversation.messages.append(Message("user", user_text))
            conversation.messages.append(Message("assistant", assistant_text))
            del conversation.messages[:-MAX_MESSAGES_PER_CONVERSATION]
