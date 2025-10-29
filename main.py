"""Main entry point for the AI Sales Assistant application."""
import uvicorn
from src.config import settings

if __name__ == "__main__":
    print("=" * 60)
    print("AI Sales Assistant - Multi-Agent System")
    print("=" * 60)
    print(f"\nStarting server on http://{settings.host}:{settings.port}")
    print("\nFeatures:")
    print("  - Intent Classification")
    print("  - Lead Qualification (BANT)")
    print("  - Sales Agent")
    print("  - Support Agent")
    print("  - LangGraph Orchestration")
    print("  - Conversation Memory")
    print("\nPress Ctrl+C to stop\n")
    print("=" * 60)

    uvicorn.run(
        "src.web.api:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
