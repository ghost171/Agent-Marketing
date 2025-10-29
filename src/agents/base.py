"""Base agent class with common functionality."""
from abc import ABC, abstractmethod
from typing import Optional, Any, Dict
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_community.chat_models import ChatOllama
from langchain_huggingface import HuggingFaceEndpoint

from ..models.schemas import ConversationState, AgentResponse
from ..config import settings


class BaseAgent(ABC):
    """Base class for all agents."""

    def __init__(
        self,
        name: str,
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        use_anthropic: bool = False,
    ):
        """Initialize the agent.

        Args:
            name: Agent name
            model_name: LLM model to use
            temperature: Model temperature
            use_anthropic: Whether to use Anthropic Claude
        """
        self.name = name
        self.temperature = temperature
        self.use_anthropic = use_anthropic
        self.llm = self._initialize_llm(model_name)

    def _initialize_llm(self, model_name: Optional[str] = None) -> BaseChatModel:
        """Initialize the language model.

        Args:
            model_name: Optional specific model name

        Returns:
            Initialized language model

        Raises:
            ValueError: If no valid LLM provider is configured
        """
        # Priority 1: Use HuggingFace if configured (FREE!)
        if settings.use_huggingface:
            if not settings.huggingface_api_key:
                raise ValueError(
                    "HuggingFace is enabled but HUGGINGFACE_API_KEY is not set.\n"
                    "Get a free key at: https://huggingface.co/settings/tokens\n"
                    "See HUGGINGFACE_SETUP.md for instructions."
                )
            return HuggingFaceEndpoint(
                repo_id=model_name or settings.huggingface_model,
                huggingfacehub_api_token=settings.huggingface_api_key,
                temperature=self.temperature,
                max_new_tokens=512
            )

        # Priority 2: Use Ollama if configured (Local FREE)
        elif settings.use_ollama:
            return ChatOllama(
                model=model_name or settings.ollama_model,
                base_url=settings.ollama_base_url,
                temperature=self.temperature,
            )

        # Priority 3: Use Anthropic if use_anthropic flag is set
        elif self.use_anthropic and settings.anthropic_api_key:
            return ChatAnthropic(
                model=model_name or settings.fallback_model,
                temperature=self.temperature,
                anthropic_api_key=settings.anthropic_api_key,
            )

        # Priority 4: Use OpenAI if API key is set
        elif settings.openai_api_key:
            kwargs = {
                "model": model_name or settings.primary_model,
                "temperature": self.temperature,
                "openai_api_key": settings.openai_api_key,
            }
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            return ChatOpenAI(**kwargs)

        # No valid configuration found
        else:
            raise ValueError(
                "No LLM provider configured! Please set up one of the following:\n\n"
                "FREE OPTIONS:\n"
                "1. HuggingFace (Recommended - 3 minutes):\n"
                "   - Get free key: https://huggingface.co/settings/tokens\n"
                "   - Set USE_HUGGINGFACE=True in .env\n"
                "   - Set HUGGINGFACE_API_KEY=hf_your_token\n"
                "   - See HUGGINGFACE_SETUP.md\n\n"
                "2. Ollama (Local, unlimited):\n"
                "   - Download: https://ollama.com/download\n"
                "   - Run: ollama pull llama3.1\n"
                "   - Set USE_OLLAMA=True in .env\n"
                "   - See OLLAMA_SETUP.md\n\n"
                "PAID OPTIONS:\n"
                "3. OpenAI: Set OPENAI_API_KEY in .env\n"
                "4. Anthropic: Set ANTHROPIC_API_KEY in .env\n\n"
                "Quick start: See QUICKSTART_FREE.md"
            )

    @abstractmethod
    async def process(
        self,
        user_message: str,
        state: ConversationState,
        **kwargs: Any
    ) -> AgentResponse:
        """Process user input and generate response.

        Args:
            user_message: User's message
            state: Current conversation state
            **kwargs: Additional parameters

        Returns:
            Agent response
        """
        pass

    def _get_conversation_history(
        self,
        state: ConversationState,
        max_messages: int = 10
    ) -> str:
        """Get formatted conversation history.

        Args:
            state: Conversation state
            max_messages: Maximum number of messages to include

        Returns:
            Formatted conversation history
        """
        recent_messages = state.messages[-max_messages:]
        history = []
        for msg in recent_messages:
            history.append(f"{msg.role.value}: {msg.content}")
        return "\n".join(history)
