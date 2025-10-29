"""Conversation memory management."""
from typing import Dict, Optional
from datetime import datetime
import uuid

from ..models.schemas import ConversationState, Message, MessageRole


class ConversationMemory:
    """In-memory conversation state storage."""

    def __init__(self):
        """Initialize the memory store."""
        self._sessions: Dict[str, ConversationState] = {}

    def create_session(self, session_id: Optional[str] = None) -> ConversationState:
        """Create a new conversation session.

        Args:
            session_id: Optional session ID, generates UUID if not provided

        Returns:
            New conversation state
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        state = ConversationState(session_id=session_id)
        self._sessions[session_id] = state
        return state

    def get_session(self, session_id: str) -> Optional[ConversationState]:
        """Get conversation state by session ID.

        Args:
            session_id: Session identifier

        Returns:
            Conversation state if found, None otherwise
        """
        return self._sessions.get(session_id)

    def update_session(self, state: ConversationState) -> None:
        """Update conversation state.

        Args:
            state: Updated conversation state
        """
        state.updated_at = datetime.now()
        self._sessions[state.session_id] = state

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict] = None
    ) -> None:
        """Add a message to conversation history.

        Args:
            session_id: Session identifier
            role: Message role
            content: Message content
            metadata: Optional metadata
        """
        state = self.get_session(session_id)
        if state:
            message = Message(
                role=role,
                content=content,
                metadata=metadata or {}
            )
            state.messages.append(message)
            self.update_session(state)

    def clear_session(self, session_id: str) -> bool:
        """Clear a conversation session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was cleared, False if not found
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def get_all_sessions(self) -> Dict[str, ConversationState]:
        """Get all active sessions.

        Returns:
            Dictionary of all sessions
        """
        return self._sessions.copy()
