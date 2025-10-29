"""FastAPI web application for the AI Sales Assistant."""
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import logging

from ..coordinator import MultiAgentCoordinator
from ..config import settings

# Configure logging
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Sales Assistant",
    description="Multi-agent AI system for sales conversations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize coordinator
coordinator = MultiAgentCoordinator()


# Request/Response models
class ChatRequest(BaseModel):
    """Chat request model."""
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    """Chat response model."""
    message: str
    session_id: str
    intent: str
    lead_score: int
    funnel_stage: str
    agent: str
    conversation_length: int


class SessionInfo(BaseModel):
    """Session information model."""
    session_id: str
    message_count: int
    funnel_stage: str
    lead_score: int
    current_intent: Optional[str]
    created_at: str
    updated_at: str


# API Endpoints
@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main chat interface."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Sales Assistant - Company</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
        }

        .chat-container {
            width: 900px;
            height: 700px;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            display: flex;
            overflow: hidden;
        }

        .sidebar {
            width: 280px;
            background: #f7f8fc;
            padding: 20px;
            border-right: 1px solid #e0e0e0;
        }

        .sidebar h2 {
            font-size: 18px;
            margin-bottom: 20px;
            color: #333;
        }

        .metrics {
            background: white;
            border-radius: 10px;
            padding: 15px;
            margin-bottom: 15px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        }

        .metric-label {
            font-size: 12px;
            color: #888;
            text-transform: uppercase;
            margin-bottom: 5px;
        }

        .metric-value {
            font-size: 18px;
            font-weight: bold;
            color: #667eea;
        }

        .chat-main {
            flex: 1;
            display: flex;
            flex-direction: column;
        }

        .chat-header {
            padding: 20px 30px;
            background: white;
            border-bottom: 1px solid #e0e0e0;
        }

        .chat-header h1 {
            font-size: 22px;
            color: #333;
            margin-bottom: 5px;
        }

        .chat-header p {
            font-size: 14px;
            color: #888;
        }

        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px 30px;
            background: #fafbfc;
        }

        .message {
            margin-bottom: 20px;
            display: flex;
            animation: slideIn 0.3s ease;
        }

        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }

        .message.user {
            justify-content: flex-end;
        }

        .message-content {
            max-width: 70%;
            padding: 12px 18px;
            border-radius: 18px;
            word-wrap: break-word;
        }

        .message.user .message-content {
            background: #667eea;
            color: white;
        }

        .message.assistant .message-content {
            background: white;
            color: #333;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }

        .chat-input {
            padding: 20px 30px;
            background: white;
            border-top: 1px solid #e0e0e0;
        }

        .input-wrapper {
            display: flex;
            gap: 10px;
        }

        #messageInput {
            flex: 1;
            padding: 12px 18px;
            border: 2px solid #e0e0e0;
            border-radius: 25px;
            font-size: 14px;
            outline: none;
            transition: border-color 0.3s;
        }

        #messageInput:focus {
            border-color: #667eea;
        }

        #sendButton {
            padding: 12px 30px;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.3s;
        }

        #sendButton:hover {
            background: #5568d3;
        }

        #sendButton:disabled {
            background: #ccc;
            cursor: not-allowed;
        }

        .typing-indicator {
            display: none;
            padding: 12px 18px;
            background: white;
            border-radius: 18px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            width: fit-content;
        }

        .typing-indicator.active {
            display: block;
        }

        .typing-indicator span {
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #667eea;
            border-radius: 50%;
            margin: 0 2px;
            animation: bounce 1.4s infinite ease-in-out;
        }

        .typing-indicator span:nth-child(1) {
            animation-delay: -0.32s;
        }

        .typing-indicator span:nth-child(2) {
            animation-delay: -0.16s;
        }

        @keyframes bounce {
            0%, 80%, 100% {
                transform: scale(0);
            }
            40% {
                transform: scale(1);
            }
        }

        .status-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
        }

        .status-awareness { background: #e3f2fd; color: #1976d2; }
        .status-interest { background: #fff3e0; color: #f57c00; }
        .status-consideration { background: #fce4ec; color: #c2185b; }
        .status-intent { background: #f3e5f5; color: #7b1fa2; }
        .status-purchase { background: #e8f5e9; color: #388e3c; }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="sidebar">
            <h2>Session Metrics</h2>
            <div class="metrics">
                <div class="metric-label">Lead Score</div>
                <div class="metric-value" id="leadScore">0/100</div>
            </div>
            <div class="metrics">
                <div class="metric-label">Funnel Stage</div>
                <div class="metric-value" id="funnelStage">
                    <span class="status-badge status-awareness">Awareness</span>
                </div>
            </div>
            <div class="metrics">
                <div class="metric-label">Intent</div>
                <div class="metric-value" id="intentType">-</div>
            </div>
            <div class="metrics">
                <div class="metric-label">Active Agent</div>
                <div class="metric-value" id="activeAgent">-</div>
            </div>
            <div class="metrics">
                <div class="metric-label">Messages</div>
                <div class="metric-value" id="messageCount">0</div>
            </div>
        </div>

        <div class="chat-main">
            <div class="chat-header">
                <h1>AI Sales Assistant</h1>
                <p>Company - International Media Buying Agency</p>
            </div>

            <div class="chat-messages" id="chatMessages">
                <div class="message assistant">
                    <div class="message-content">
                        Hello! I'm your AI assistant from Company. We're an international media buying agency specializing in FinTech, EdTech, and Info-business with operations in 50+ countries. How can I help you today?
                    </div>
                </div>
            </div>

            <div class="chat-input">
                <div class="input-wrapper">
                    <input type="text" id="messageInput" placeholder="Type your message..." />
                    <button id="sendButton">Send</button>
                </div>
            </div>
        </div>
    </div>

    <script>
        let sessionId = null;

        const chatMessages = document.getElementById('chatMessages');
        const messageInput = document.getElementById('messageInput');
        const sendButton = document.getElementById('sendButton');

        // Initialize
        messageInput.focus();

        // Send message on button click
        sendButton.addEventListener('click', sendMessage);

        // Send message on Enter key
        messageInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });

        async function sendMessage() {
            const message = messageInput.value.trim();
            if (!message) return;

            // Disable input
            messageInput.disabled = true;
            sendButton.disabled = true;

            // Add user message to chat
            addMessage(message, 'user');
            messageInput.value = '';

            // Show typing indicator
            const typingIndicator = addTypingIndicator();

            try {
                // Send to API
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        message: message,
                        session_id: sessionId
                    })
                });

                const data = await response.json();

                // Update session ID
                sessionId = data.session_id;

                // Remove typing indicator
                typingIndicator.remove();

                // Add assistant response
                addMessage(data.message, 'assistant');

                // Update metrics
                updateMetrics(data);

            } catch (error) {
                console.error('Error:', error);
                typingIndicator.remove();
                addMessage('Sorry, I encountered an error. Please try again.', 'assistant');
            }

            // Re-enable input
            messageInput.disabled = false;
            sendButton.disabled = false;
            messageInput.focus();
        }

        function addMessage(content, role) {
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;

            const contentDiv = document.createElement('div');
            contentDiv.className = 'message-content';
            contentDiv.textContent = content;

            messageDiv.appendChild(contentDiv);
            chatMessages.appendChild(messageDiv);

            // Scroll to bottom
            chatMessages.scrollTop = chatMessages.scrollHeight;

            return messageDiv;
        }

        function addTypingIndicator() {
            const typingDiv = document.createElement('div');
            typingDiv.className = 'typing-indicator active';
            typingDiv.innerHTML = '<span></span><span></span><span></span>';
            chatMessages.appendChild(typingDiv);
            chatMessages.scrollTop = chatMessages.scrollHeight;
            return typingDiv;
        }

        function updateMetrics(data) {
            document.getElementById('leadScore').textContent = `${data.lead_score}/100`;
            document.getElementById('intentType').textContent = data.intent || '-';
            document.getElementById('activeAgent').textContent = data.agent || '-';
            document.getElementById('messageCount').textContent = data.conversation_length || 0;

            // Update funnel stage with badge
            const funnelStage = data.funnel_stage || 'awareness';
            const badge = document.createElement('span');
            badge.className = `status-badge status-${funnelStage}`;
            badge.textContent = funnelStage.charAt(0).toUpperCase() + funnelStage.slice(1);

            const funnelStageElement = document.getElementById('funnelStage');
            funnelStageElement.innerHTML = '';
            funnelStageElement.appendChild(badge);
        }
    </script>
</body>
</html>
    """


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat messages.

    Args:
        request: Chat request with message and optional session_id

    Returns:
        Chat response with AI message and metadata
    """
    try:
        # Generate session ID if not provided
        session_id = request.session_id
        if not session_id:
            session_id = coordinator.memory.create_session().session_id

        # Process message through coordinator
        response = await coordinator.process_message(
            session_id=session_id,
            user_message=request.message
        )

        return ChatResponse(**response)

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        logger.error(f"Error processing chat message: {e}\n{error_details}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/session/{session_id}", response_model=SessionInfo)
async def get_session(session_id: str):
    """Get session information.

    Args:
        session_id: Session identifier

    Returns:
        Session information
    """
    try:
        info = coordinator.get_session_info(session_id)
        if "error" in info:
            raise HTTPException(status_code=404, detail=info["error"])
        return SessionInfo(**info)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "1.0.0"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower()
    )
