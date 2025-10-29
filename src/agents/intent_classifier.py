"""Intent classification agent using structured output."""
from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from .base import BaseAgent
from ..models.schemas import ConversationState, AgentResponse, UserIntent, IntentType


class IntentClassifierAgent(BaseAgent):
    """Agent for classifying user intents with function calling."""

    def __init__(self, **kwargs):
        super().__init__(name="IntentClassifier", temperature=0.3, **kwargs)
        self.parser = PydanticOutputParser(pydantic_object=UserIntent)

    async def process(
        self,
        user_message: str,
        state: ConversationState,
        **kwargs: Any
    ) -> AgentResponse:
        """Classify user intent from message.

        Args:
            user_message: User's message
            state: Current conversation state

        Returns:
            Agent response with classified intent
        """
        system_prompt = """You are an expert intent classifier for a sales conversation.
Your task is to analyze the user's message and classify their intent.

Intent Categories:
- INQUIRY: General questions about products/services
- QUALIFICATION: User is interested and wants to learn more details
- PURCHASE: User is ready to buy or take next steps
- SUPPORT: User needs help with technical issues or existing services
- OBJECTION: User has concerns, doubts, or objections
- CHITCHAT: Small talk or off-topic conversation

Consider:
1. The current message context
2. Previous conversation history
3. Keywords and sentiment
4. Sales funnel stage

{format_instructions}
"""

        user_prompt = """Current conversation stage: {funnel_stage}

Previous context:
{history}

User's current message: {user_message}

Classify the user's intent and provide confidence score, relevant keywords, and reasoning."""

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", user_prompt)
        ])

        # Create chain with structured output
        chain = prompt | self.llm.with_structured_output(UserIntent)

        # Get conversation history
        history = self._get_conversation_history(state, max_messages=5)

        # Invoke the chain
        try:
            intent: UserIntent = await chain.ainvoke({
                "format_instructions": self.parser.get_format_instructions(),
                "funnel_stage": state.funnel_stage.value,
                "history": history if history else "No previous conversation",
                "user_message": user_message
            })

            return AgentResponse(
                agent_name=self.name,
                message=f"Classified intent as {intent.intent_type.value} with {intent.confidence:.2%} confidence",
                intent=intent,
                metadata={
                    "keywords": intent.keywords,
                    "reasoning": intent.reasoning
                }
            )

        except Exception as e:
            # Fallback to INQUIRY on error
            fallback_intent = UserIntent(
                intent_type=IntentType.INQUIRY,
                confidence=0.5,
                reasoning=f"Error in classification: {str(e)}"
            )

            return AgentResponse(
                agent_name=self.name,
                message="Intent classification failed, defaulting to INQUIRY",
                intent=fallback_intent,
                metadata={"error": str(e)}
            )
