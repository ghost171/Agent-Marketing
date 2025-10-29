"""Test OpenRouter connection with structured output."""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# Load environment
load_dotenv()

# Get API key
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model = os.getenv("PRIMARY_MODEL", "meta-llama/llama-3.1-70b-instruct")

print("=" * 60)
print("Testing OpenRouter Connection")
print("=" * 60)
print(f"API Key: {api_key[:15]}..." if api_key else "NO API KEY")
print(f"Base URL: {base_url}")
print(f"Model: {model}")
print("=" * 60)

# Define a simple schema for testing
class TestResponse(BaseModel):
    """Test response structure."""
    answer: str = Field(description="The answer to the question")
    confidence: int = Field(ge=0, le=100, description="Confidence level 0-100")

try:
    # Create OpenAI client with OpenRouter
    print("\n1. Creating OpenRouter client...")
    llm = ChatOpenAI(
        model=model,
        temperature=0.7,
        openai_api_key=api_key,
        base_url=base_url
    )
    print("[OK] Client created successfully!")

    # Test basic generation
    print("\n2. Testing basic text generation...")
    response = llm.invoke("What is 2+2? Answer in one sentence.")
    print(f"[OK] Response: {response.content}")

    # Test structured output (critical for this project!)
    print("\n3. Testing structured output (CRITICAL)...")
    structured_llm = llm.with_structured_output(TestResponse)

    result = structured_llm.invoke(
        "What is the capital of France? Be confident in your answer."
    )

    print("[OK] Structured output works!")
    print(f"Answer: {result.answer}")
    print(f"Confidence: {result.confidence}")

    print("\n" + "=" * 60)
    print("[SUCCESS] OpenRouter test PASSED!")
    print("=" * 60)
    print("\n[OK] Everything works! You can now run: python main.py")
    print("\nThe system is ready to use with OpenRouter!")

except Exception as e:
    print("\n[ERROR] Error occurred:")
    print(f"Error type: {type(e).__name__}")
    print(f"Error message: {str(e)}")

    import traceback
    print("\nFull traceback:")
    print(traceback.format_exc())

    print("\n" + "=" * 60)
    print("TROUBLESHOOTING:")
    print("=" * 60)
    print("1. Make sure you got your API key from: https://openrouter.ai/keys")
    print("2. Check that your API key is set in .env file")
    print("3. API key should start with: sk-or-v1-")
    print("4. Make sure OPENAI_BASE_URL=https://openrouter.ai/api/v1")
    print("\nSee OPENROUTER_SETUP.md for detailed instructions")
