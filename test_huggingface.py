"""Test HuggingFace connection."""
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint

# Load environment
load_dotenv()

# Get API key
api_key = os.getenv("HUGGINGFACE_API_KEY")
model = os.getenv("HUGGINGFACE_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")

print("=" * 60)
print("Testing HuggingFace Connection")
print("=" * 60)
print(f"API Key: {api_key[:10]}..." if api_key else "NO API KEY")
print(f"Model: {model}")
print("=" * 60)

try:
    # Create endpoint
    print("\n1. Creating HuggingFace endpoint...")
    llm = HuggingFaceEndpoint(
        repo_id=model,
        huggingfacehub_api_token=api_key,
        temperature=0.7,
        max_new_tokens=100
    )
    print("[OK] Endpoint created successfully!")

    # Test generation
    print("\n2. Testing text generation...")
    print("Sending test prompt...")

    response = llm.invoke("Hello! What is 2+2?")

    print("\n[OK] Response received!")
    print("=" * 60)
    print("Response:")
    print(response)
    print("=" * 60)
    print("\n[SUCCESS] HuggingFace connection test PASSED!")
    print("\nYou can now run: python main.py")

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
    print("1. Check your API key is correct")
    print("2. Make sure you have internet connection")
    print("3. The model might be loading (first time can take 30-60 seconds)")
    print("4. Try again in a few seconds")
    print("\nGet a new key at: https://huggingface.co/settings/tokens")
