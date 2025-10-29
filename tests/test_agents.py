"""Unit tests for agent functionality."""
import pytest
from src.agents import IntentClassifierAgent, LeadQualifierAgent, SalesAgent, SupportAgent
from src.models.schemas import ConversationState, IntentType, SalesFunnelStage
from src.memory import ConversationMemory


@pytest.fixture
def conversation_state():
    """Create a test conversation state."""
    return ConversationState(
        session_id="test-session",
        funnel_stage=SalesFunnelStage.AWARENESS
    )


@pytest.fixture
def memory():
    """Create a test memory instance."""
    return ConversationMemory()


@pytest.mark.asyncio
async def test_intent_classifier_inquiry(conversation_state):
    """Test intent classification for inquiry."""
    agent = IntentClassifierAgent()
    message = "What services do you offer?"

    response = await agent.process(message, conversation_state)

    assert response.intent is not None
    assert response.intent.intent_type == IntentType.INQUIRY
    assert 0 <= response.intent.confidence <= 1


@pytest.mark.asyncio
async def test_intent_classifier_purchase(conversation_state):
    """Test intent classification for purchase intent."""
    agent = IntentClassifierAgent()
    message = "I want to sign up for your services"

    response = await agent.process(message, conversation_state)

    assert response.intent is not None
    assert response.intent.intent_type == IntentType.PURCHASE
    assert response.intent.confidence > 0.5


@pytest.mark.asyncio
async def test_lead_qualifier_scoring(conversation_state):
    """Test lead qualification scoring."""
    agent = LeadQualifierAgent()
    message = "I'm the CMO of a FinTech startup with $100k budget, need to start ASAP"

    response = await agent.process(message, conversation_state)

    assert response.lead_score is not None
    assert response.lead_score.score > 60  # Should be high quality lead
    assert response.lead_score.budget_fit is not None
    assert response.lead_score.authority is not None


@pytest.mark.asyncio
async def test_sales_agent_response(conversation_state):
    """Test sales agent response generation."""
    agent = SalesAgent()
    message = "Tell me about your media buying services"

    response = await agent.process(message, conversation_state)

    assert response.message is not None
    assert len(response.message) > 0
    assert "media buying" in response.message.lower() or "fintech" in response.message.lower()


@pytest.mark.asyncio
async def test_support_agent_response(conversation_state):
    """Test support agent response."""
    agent = SupportAgent()
    message = "How do I track campaign performance?"

    response = await agent.process(message, conversation_state)

    assert response.message is not None
    assert len(response.message) > 0


def test_memory_create_session(memory):
    """Test session creation in memory."""
    session = memory.create_session()

    assert session.session_id is not None
    assert len(session.messages) == 0


def test_memory_add_message(memory):
    """Test adding messages to memory."""
    from src.models.schemas import MessageRole

    session = memory.create_session()
    memory.add_message(session.session_id, MessageRole.USER, "Hello")

    retrieved_session = memory.get_session(session.session_id)
    assert len(retrieved_session.messages) == 1
    assert retrieved_session.messages[0].content == "Hello"


def test_memory_get_nonexistent_session(memory):
    """Test retrieving non-existent session."""
    session = memory.get_session("nonexistent")
    assert session is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
