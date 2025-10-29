"""Lead qualification agent using BANT framework."""
from typing import Any
from langchain_core.prompts import ChatPromptTemplate

from .base import BaseAgent
from ..models.schemas import ConversationState, AgentResponse, LeadScore, SalesFunnelStage


class LeadQualifierAgent(BaseAgent):
    """Agent for qualifying leads using BANT (Budget, Authority, Need, Timeline)."""

    def __init__(self, **kwargs):
        super().__init__(name="LeadQualifier", temperature=0.4, **kwargs)

    async def process(
        self,
        user_message: str,
        state: ConversationState,
        **kwargs: Any
    ) -> AgentResponse:
        """Qualify lead and score based on BANT.

        Args:
            user_message: User's message
            state: Current conversation state

        Returns:
            Agent response with lead score
        """
        system_prompt = """You are an expert lead qualification specialist for a media buying agency.
Your agency works in FinTech, EdTech, and Info-business verticals with a production center.

Your task is to assess lead quality using the BANT framework:
- Budget: Does the prospect have budget? (mention of budget, company size, revenue)
- Authority: Is this person a decision-maker? (role, title, decision-making power)
- Need: Does the prospect have a clear need for our services? (pain points, goals)
- Timeline: When do they need a solution? (urgency, timeline mentions)

Provide a score from 0-100 where:
- 0-30: Low quality lead (no budget, no authority, unclear need)
- 31-60: Medium quality lead (some indicators present)
- 61-85: High quality lead (most criteria met)
- 86-100: Hot lead (all criteria met, ready to buy)

Also identify:
1. Pain points mentioned
2. Next best action to move them forward
3. Current funnel stage
"""

        user_prompt = """Conversation history:
{history}

Current lead information collected:
{user_info}

Previous lead score: {previous_score}

Latest user message: {user_message}

Based on all information, provide:
1. Overall lead score (0-100)
2. Budget fit assessment
3. Authority level assessment
4. Need clarity assessment
5. Timeline urgency
6. Identified pain points
7. Next recommended action
8. Suggested funnel stage

Respond in JSON format:
{{
    "score": <number 0-100>,
    "budget_fit": "<assessment>",
    "authority": "<assessment>",
    "need": "<assessment>",
    "timeline": "<assessment>",
    "pain_points": ["<point1>", "<point2>"],
    "next_action": "<recommendation>",
    "funnel_stage": "<stage>"
}}"""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", user_prompt)
        ])

        # Get conversation history
        history = self._get_conversation_history(state, max_messages=10)

        # Get previous score
        previous_score = state.lead_score.score if state.lead_score else 0

        # Create chain with structured output
        chain = prompt | self.llm.with_structured_output(LeadScore)

        try:
            lead_score: LeadScore = await chain.ainvoke({
                "history": history if history else "No previous conversation",
                "user_info": str(state.user_info) if state.user_info else "None collected",
                "previous_score": previous_score,
                "user_message": user_message
            })

            # Determine funnel stage based on score
            if lead_score.score >= 80:
                funnel_stage = SalesFunnelStage.PURCHASE
            elif lead_score.score >= 60:
                funnel_stage = SalesFunnelStage.INTENT
            elif lead_score.score >= 40:
                funnel_stage = SalesFunnelStage.CONSIDERATION
            elif lead_score.score >= 20:
                funnel_stage = SalesFunnelStage.INTEREST
            else:
                funnel_stage = SalesFunnelStage.AWARENESS

            message = self._generate_qualifier_message(lead_score)

            return AgentResponse(
                agent_name=self.name,
                message=message,
                lead_score=lead_score,
                suggested_action=lead_score.next_action,
                metadata={
                    "funnel_stage": funnel_stage.value,
                    "bant_summary": {
                        "budget": lead_score.budget_fit,
                        "authority": lead_score.authority,
                        "need": lead_score.need,
                        "timeline": lead_score.timeline
                    }
                }
            )

        except Exception as e:
            # Fallback scoring
            fallback_score = LeadScore(
                score=previous_score if previous_score else 30,
                next_action="Continue conversation to gather more information"
            )

            return AgentResponse(
                agent_name=self.name,
                message="Lead qualification in progress...",
                lead_score=fallback_score,
                metadata={"error": str(e)}
            )

    def _generate_qualifier_message(self, lead_score: LeadScore) -> str:
        """Generate human-readable message from lead score.

        Args:
            lead_score: Lead scoring data

        Returns:
            Formatted message
        """
        if lead_score.score >= 80:
            quality = "HOT LEAD"
        elif lead_score.score >= 60:
            quality = "High Quality Lead"
        elif lead_score.score >= 40:
            quality = "Medium Quality Lead"
        else:
            quality = "Early Stage Lead"

        message = f"Lead Quality: {quality} (Score: {lead_score.score}/100)\n\n"

        if lead_score.pain_points:
            message += f"Pain Points: {', '.join(lead_score.pain_points)}\n"

        message += f"Next Action: {lead_score.next_action}"

        return message
