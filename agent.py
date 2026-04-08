"""
Text Summarization Agent using Google ADK + Gemini via Vertex AI.
This agent accepts text input and returns a concise summary.
"""

from google.adk.agents import Agent

SYSTEM_PROMPT = """You are a professional text summarization assistant.
When given a piece of text, you produce a clear, concise summary that captures
the key points in 2-5 sentences. Be accurate, neutral, and informative.
"""

def create_agent() -> Agent:
    """Create and return the summarization agent."""
    agent = Agent(
        name="summarizer",
        model="gemini-2.5-flash-lite",
        description="A text summarization agent powered by Gemini on Vertex AI.",
        instruction=SYSTEM_PROMPT,
    )
    return agent
