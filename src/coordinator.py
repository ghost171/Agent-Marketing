"""Multi-agent coordinator using LangGraph."""
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from .models.schemas import (
    ConversationState,
    Message,
    MessageRole,
    IntentType,
    SalesFunnelStage,
    AgentResponse
)
from .agents import (
    IntentClassifierAgent,
    LeadQualifierAgent,
    SalesAgent,
    SupportAgent
)
from .memory import ConversationMemory


class GraphState(TypedDict):
    """State for the LangGraph workflow."""
    messages: Annotated[list, add_messages]
    session_id: str
    current_intent: str
    lead_score: int
    funnel_stage: str
    next_agent: str
    final_response: str


class MultiAgentCoordinator:
    """Coordinates multiple agents using LangGraph."""

    def __init__(self):
        """Initialize the coordinator and agents."""
        self.memory = ConversationMemory()

        # Initialize agents
        self.intent_classifier = IntentClassifierAgent()
        self.lead_qualifier = LeadQualifierAgent()
        self.sales_agent = SalesAgent()
        self.support_agent = SupportAgent()

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow.

        Returns:
            Compiled state graph
        """
        # Create the graph
        workflow = StateGraph(GraphState)

        # Add nodes
        workflow.add_node("classify_intent", self._classify_intent_node)
        workflow.add_node("qualify_lead", self._qualify_lead_node)
        workflow.add_node("sales_response", self._sales_response_node)
        workflow.add_node("support_response", self._support_response_node)

        # Define the flow
        workflow.set_entry_point("classify_intent")

        # After classification, always qualify the lead
        workflow.add_edge("classify_intent", "qualify_lead")

        # After qualification, route to appropriate agent
        workflow.add_conditional_edges(
            "qualify_lead",
            self._route_to_agent,
            {
                "sales": "sales_response",
                "support": "support_response",
            }
        )

        # Both agents end the workflow
        workflow.add_edge("sales_response", END)
        workflow.add_edge("support_response", END)

        return workflow.compile()

    async def _classify_intent_node(self, state: GraphState) -> GraphState:
        """Node for intent classification.

        Args:
            state: Current graph state

        Returns:
            Updated state
        """
        # Get conversation state
        conv_state = self.memory.get_session(state["session_id"])
        if not conv_state:
            conv_state = self.memory.create_session(state["session_id"])

        # Get the latest user message
        last_message = state["messages"][-1]
        user_message = last_message.get("content") if isinstance(last_message, dict) else last_message.content

        # Classify intent
        response = await self.intent_classifier.process(user_message, conv_state)

        # Update state
        if response.intent:
            conv_state.current_intent = response.intent
            state["current_intent"] = response.intent.intent_type.value

        self.memory.update_session(conv_state)

        return state

    async def _qualify_lead_node(self, state: GraphState) -> GraphState:
        """Node for lead qualification.

        Args:
            state: Current graph state

        Returns:
            Updated state
        """
        # Get conversation state
        conv_state = self.memory.get_session(state["session_id"])

        # Get the latest user message
        last_message = state["messages"][-1]
        user_message = last_message.get("content") if isinstance(last_message, dict) else last_message.content

        # Qualify lead
        response = await self.lead_qualifier.process(user_message, conv_state)

        # Update state
        if response.lead_score:
            conv_state.lead_score = response.lead_score
            state["lead_score"] = response.lead_score.score

            # Update funnel stage based on metadata
            if "funnel_stage" in response.metadata:
                new_stage = response.metadata["funnel_stage"]
                conv_state.funnel_stage = SalesFunnelStage(new_stage)
                state["funnel_stage"] = new_stage

        self.memory.update_session(conv_state)

        return state

    def _route_to_agent(self, state: GraphState) -> Literal["sales", "support"]:
        """Route to appropriate agent based on intent.

        Args:
            state: Current graph state

        Returns:
            Next agent to handle the conversation
        """
        intent = state.get("current_intent", "inquiry")

        # Route to support agent for support queries
        if intent == IntentType.SUPPORT.value:
            return "support"

        # Route to sales agent for all other intents
        return "sales"

    async def _sales_response_node(self, state: GraphState) -> GraphState:
        """Node for sales agent response.

        Args:
            state: Current graph state

        Returns:
            Updated state with response
        """
        # Get conversation state
        conv_state = self.memory.get_session(state["session_id"])

        # Get the latest user message
        last_message = state["messages"][-1]
        user_message = last_message.get("content") if isinstance(last_message, dict) else last_message.content

        # Generate sales response
        response = await self.sales_agent.process(user_message, conv_state)

        # Update state
        state["final_response"] = response.message
        state["next_agent"] = "sales"

        # Add assistant message to memory
        self.memory.add_message(
            state["session_id"],
            MessageRole.ASSISTANT,
            response.message,
            metadata=response.metadata
        )

        return state

    async def _support_response_node(self, state: GraphState) -> GraphState:
        """Node for support agent response.

        Args:
            state: Current graph state

        Returns:
            Updated state with response
        """
        # Get conversation state
        conv_state = self.memory.get_session(state["session_id"])

        # Get the latest user message
        last_message = state["messages"][-1]
        user_message = last_message.get("content") if isinstance(last_message, dict) else last_message.content

        # Generate support response
        response = await self.support_agent.process(user_message, conv_state)

        # Check if should escalate to sales
        if response.metadata.get("escalate_to_sales", False):
            # Re-route to sales agent
            response = await self.sales_agent.process(user_message, conv_state)
            state["next_agent"] = "sales"
        else:
            state["next_agent"] = "support"

        # Update state
        state["final_response"] = response.message

        # Add assistant message to memory
        self.memory.add_message(
            state["session_id"],
            MessageRole.ASSISTANT,
            response.message,
            metadata=response.metadata
        )

        return state

    async def process_message(
        self,
        session_id: str,
        user_message: str
    ) -> dict:
        """Process a user message through the multi-agent system.

        Args:
            session_id: Session identifier
            user_message: User's message

        Returns:
            Response dictionary with message and metadata
        """
        # Get or create session
        conv_state = self.memory.get_session(session_id)
        if not conv_state:
            conv_state = self.memory.create_session(session_id)

        # Add user message to memory
        self.memory.add_message(
            session_id,
            MessageRole.USER,
            user_message
        )

        # Create initial graph state
        initial_state = GraphState(
            messages=[{"role": "user", "content": user_message}],
            session_id=session_id,
            current_intent="inquiry",
            lead_score=conv_state.lead_score.score if conv_state.lead_score else 0,
            funnel_stage=conv_state.funnel_stage.value,
            next_agent="",
            final_response=""
        )

        # Run the graph
        final_state = await self.graph.ainvoke(initial_state)

        # Get updated conversation state
        conv_state = self.memory.get_session(session_id)

        # Return response with metadata
        return {
            "message": final_state["final_response"],
            "session_id": session_id,
            "intent": final_state.get("current_intent", "unknown"),
            "lead_score": final_state.get("lead_score", 0),
            "funnel_stage": final_state.get("funnel_stage", "awareness"),
            "agent": final_state.get("next_agent", "unknown"),
            "conversation_length": len(conv_state.messages) if conv_state else 0
        }

    def get_session_info(self, session_id: str) -> dict:
        """Get session information.

        Args:
            session_id: Session identifier

        Returns:
            Session information dictionary
        """
        state = self.memory.get_session(session_id)
        if not state:
            return {"error": "Session not found"}

        return {
            "session_id": session_id,
            "message_count": len(state.messages),
            "funnel_stage": state.funnel_stage.value,
            "lead_score": state.lead_score.score if state.lead_score else 0,
            "current_intent": state.current_intent.intent_type.value if state.current_intent else None,
            "created_at": state.created_at.isoformat(),
            "updated_at": state.updated_at.isoformat()
        }
