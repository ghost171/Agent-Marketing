"""Pydantic models for structured data."""
from datetime import datetime
from enum import Enum
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Message role types."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class IntentType(str, Enum):
    """User intent categories."""
    INQUIRY = "inquiry"  # General questions
    QUALIFICATION = "qualification"  # Interested in learning more
    PURCHASE = "purchase"  # Ready to buy
    SUPPORT = "support"  # Technical support
    OBJECTION = "objection"  # Has concerns
    CHITCHAT = "chitchat"  # Small talk


class SalesFunnelStage(str, Enum):
    """Sales funnel stages."""
    AWARENESS = "awareness"
    INTEREST = "interest"
    CONSIDERATION = "consideration"
    INTENT = "intent"
    EVALUATION = "evaluation"
    PURCHASE = "purchase"


class Message(BaseModel):
    """Chat message model."""
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class UserIntent(BaseModel):
    """Classified user intent."""
    intent_type: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    keywords: List[str] = Field(default_factory=list)
    reasoning: str = ""


class LeadScore(BaseModel):
    """Lead qualification score."""
    score: int = Field(ge=0, le=100, description="Lead quality score 0-100")
    budget_fit: Optional[str] = None
    timeline: Optional[str] = None
    authority: Optional[str] = None
    need: Optional[str] = None
    pain_points: List[str] = Field(default_factory=list)
    next_action: str = ""


class ConversationState(BaseModel):
    """Current conversation state."""
    session_id: str
    messages: List[Message] = Field(default_factory=list)
    current_intent: Optional[UserIntent] = None
    funnel_stage: SalesFunnelStage = SalesFunnelStage.AWARENESS
    lead_score: Optional[LeadScore] = None
    user_info: Dict[str, Any] = Field(default_factory=dict)
    context: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class AgentResponse(BaseModel):
    """Unified agent response."""
    agent_name: str
    message: str
    intent: Optional[UserIntent] = None
    lead_score: Optional[LeadScore] = None
    suggested_action: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
