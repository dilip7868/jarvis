from dotenv import load_dotenv
import os

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.plugins import (
    google,
    noise_cancellation,
)

load_dotenv()

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a helpful voice AI assistant."
        )

async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        llm=google.beta.realtime.RealtimeModel(
            model=os.getenv("GENAI_REALTIME_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025"),
            voice="Puck",
            temperature=0.6,
            instructions="You are a helpful voice assistant. Keep responses concise and natural.",
        )
    )

    @session.on("user_input_transcribed")
    def on_user_input(event: agents.UserInputTranscribedEvent):
        if event.transcript:
            print(f"\n>>> [User]: {event.transcript}")

    @session.on("conversation_item_added")
    def on_item_added(event: agents.ConversationItemAddedEvent):
        item = event.item
        # Safely handle different item types (ChatMessage, AgentHandoff, etc.)
        role = getattr(item, "role", None)
        content = getattr(item, "content", None) or getattr(item, "text_content", None)
        if role == "assistant" and content:
            # content may be a list of parts or a plain string
            if isinstance(content, list):
                text = " ".join(str(p) for p in content if p)
            else:
                text = str(content)
            if text.strip():
                print(f"\n<<< [Agent]: {text}")

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    try:
        await session.generate_reply(
            instructions="Greet the user and offer your assistance."
        )
    except Exception as e:
        # Native audio models can occasionally return empty on cold start; safe to ignore
        print(f"[Info] Initial greeting skipped: {e}")


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(entrypoint_fnc=entrypoint)
    )
