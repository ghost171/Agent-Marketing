"""Support agent for handling technical and service questions."""
from typing import Any
from langchain_core.messages import SystemMessage, HumanMessage

from .base import BaseAgent
from ..models.schemas import ConversationState, AgentResponse


class SupportAgent(BaseAgent):
    """Agent specialized in customer support and technical assistance."""

    def __init__(self, **kwargs):
        super().__init__(name="SupportAgent", temperature=0.5, **kwargs)

    async def process(
        self,
        user_message: str,
        state: ConversationState,
        **kwargs: Any
    ) -> AgentResponse:
        """Generate support-focused response.

        Args:
            user_message: User's message
            state: Current conversation state

        Returns:
            Agent response for support queries
        """
        system_prompt = """You are a knowledgeable customer support specialist for Company,
an international media buying agency.

Service areas you support:
- Media buying campaigns (FinTech, EdTech, Info-business)
- Traffic management and optimization
- Production center services (creative, content)
- Campaign analytics and reporting
- Lead generation systems
- Account management

Your responsibilities:
1. Answer technical questions clearly
2. Explain services and processes
3. Troubleshoot issues
4. Provide documentation and resources
5. Escalate to sales when appropriate

Support guidelines:
- Be patient and clear
- Use simple language, avoid jargon unless needed
- Provide step-by-step guidance
- Offer additional resources
- Know when to hand off to sales team

If the question is:
- About pricing/buying → Suggest connecting with sales
- Technical issue → Provide solution or escalation path
- General inquiry → Answer and ask if they need more help
"""

        # Get conversation history
        history = self._get_conversation_history(state, max_messages=5)

        user_prompt = f"""Previous conversation:
{history if history else "First interaction"}

User question: {user_message}

Provide a helpful support response that:
1. Directly answers their question
2. Is clear and actionable
3. Offers additional help if needed
4. Redirects to sales if it's a purchasing question

Keep response concise and helpful (under 120 words)."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        try:
            response = await self.llm.ainvoke(messages)
            response_text = response.content

            # Check if should escalate to sales
            escalate_to_sales = self._should_escalate_to_sales(user_message)

            suggested_action = (
                "Transfer to sales agent"
                if escalate_to_sales
                else "Continue support conversation"
            )

            return AgentResponse(
                agent_name=self.name,
                message=response_text,
                suggested_action=suggested_action,
                metadata={
                    "escalate_to_sales": escalate_to_sales,
                    "support_category": self._categorize_support_query(user_message)
                }
            )

        except Exception as e:
            return AgentResponse(
                agent_name=self.name,
                message="I'm here to help! Could you please provide more details about your question?",
                metadata={"error": str(e)}
            )

    def _should_escalate_to_sales(self, message: str) -> bool:
        """Check if query should be escalated to sales.

        Args:
            message: User's message

        Returns:
            True if should escalate
        """
        sales_keywords = [
            "price", "pricing", "cost", "buy", "purchase",
            "plan", "package", "quote", "demo", "trial",
            "sign up", "get started", "contract"
        ]

        message_lower = message.lower()
        return any(keyword in message_lower for keyword in sales_keywords)

    def _categorize_support_query(self, message: str) -> str:
        """Categorize the support query.

        Args:
            message: User's message

        Returns:
            Category name
        """
        message_lower = message.lower()

        if any(word in message_lower for word in ["campaign", "traffic", "leads"]):
            return "campaign_management"
        elif any(word in message_lower for word in ["report", "analytics", "data", "metrics"]):
            return "reporting"
        elif any(word in message_lower for word in ["creative", "content", "production"]):
            return "production"
        elif any(word in message_lower for word in ["account", "login", "access"]):
            return "account_management"
        else:
            return "general_inquiry"
