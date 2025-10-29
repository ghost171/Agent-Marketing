"""Sales agent for guiding users through the sales funnel."""
from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

from .base import BaseAgent
from ..models.schemas import ConversationState, AgentResponse, IntentType


class SalesAgent(BaseAgent):
    """Agent specialized in sales conversations and funnel progression."""

    def __init__(self, **kwargs):
        super().__init__(name="SalesAgent", temperature=0.7, **kwargs)

    async def process(
        self,
        user_message: str,
        state: ConversationState,
        **kwargs: Any
    ) -> AgentResponse:
        """Generate sales-focused response.

        Args:
            user_message: User's message
            state: Current conversation state

        Returns:
            Agent response optimized for sales
        """
        # Get current context
        intent_type = state.current_intent.intent_type if state.current_intent else IntentType.INQUIRY
        lead_score = state.lead_score.score if state.lead_score else 0
        funnel_stage = state.funnel_stage.value

        system_prompt = f"""You are a highly skilled sales consultant for Company,
an international media buying agency specializing in FinTech, EdTech, and Info-business with 5+ years
of experience operating in 50+ countries.

Your offerings include:
- Media buying services in FinTech, EdTech, Info-business
- Production center services
- Traffic generation and management
- Lead generation campaigns
- Performance marketing

Current situation:
- User Intent: {intent_type.value}
- Lead Score: {lead_score}/100
- Funnel Stage: {funnel_stage}
- Pain Points: {state.lead_score.pain_points if state.lead_score else "Unknown"}

Your goals:
1. Build rapport and trust
2. Understand their specific needs and pain points
3. Present solutions that match their requirements
4. Handle objections professionally
5. Move them to the next funnel stage
6. Ask for commitment when appropriate

Guidelines:
- Be consultative, not pushy
- Use personalization based on their industry/needs
- Provide social proof when relevant (5+ years, 50+ countries)
- Ask qualifying questions naturally
- Create urgency when appropriate
- Be confident but empathetic

Response style:
- Professional yet friendly
- Clear and concise
- Action-oriented
- Include a relevant question or CTA
"""

        # Get conversation history
        history = self._get_conversation_history(state, max_messages=6)

        user_prompt = f"""Conversation history:
{history if history else "First interaction"}

User says: {user_message}

Provide a response that:
1. Addresses their message directly
2. Advances the conversation toward sale
3. Includes a strategic question or call-to-action
4. Maintains natural conversation flow

Keep response under 150 words."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            response = await self.llm.ainvoke(messages)
            response_text = response.content

            # Determine suggested action based on context
            suggested_action = self._determine_next_action(
                intent_type,
                lead_score,
                funnel_stage
            )

            return AgentResponse(
                agent_name=self.name,
                message=response_text,
                suggested_action=suggested_action,
                metadata={
                    "intent_handled": intent_type.value,
                    "funnel_stage": funnel_stage,
                    "lead_score": lead_score
                }
            )

        except Exception as e:
            return AgentResponse(
                agent_name=self.name,
                message="I'd love to learn more about your needs. What specific challenges are you facing with your current marketing efforts?",
                metadata={"error": str(e)}
            )

    def _determine_next_action(
        self,
        intent_type: IntentType,
        lead_score: int,
        funnel_stage: str
    ) -> str:
        """Determine the next best action.

        Args:
            intent_type: User's intent
            lead_score: Lead quality score
            funnel_stage: Current funnel stage

        Returns:
            Suggested next action
        """
        if lead_score >= 80:
            return "Present pricing and schedule demo/call"
        elif lead_score >= 60:
            return "Share case studies and success metrics"
        elif intent_type == IntentType.OBJECTION:
            return "Address concerns and provide reassurance"
        elif intent_type == IntentType.PURCHASE:
            return "Provide clear next steps for onboarding"
        elif funnel_stage in ["interest", "consideration"]:
            return "Ask qualifying questions about budget and timeline"
        else:
            return "Build rapport and uncover pain points"
