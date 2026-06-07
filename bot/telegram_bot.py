"""Telegram bot interface to the LangGraph agent.

Run:  python -m bot.telegram_bot

This talks DIRECTLY to the compiled agent graph (no FastAPI layer yet). It
exposes three things to Telegram:
  * /start            — a short introduction.
  * any text message  — forwarded to the agent; the reply streams back as it's
                        generated (the placeholder message is edited in place).
  * any voice message — downloaded, transcribed with OpenAI Whisper, then handled
                        exactly like a text message.

Per-chat conversation history lives in `context.chat_data`, so each Telegram
chat gets its own independent, multi-turn conversation with the agent.

IMPORTANT: load_dotenv() runs BEFORE importing the graph, because agent/graph.py
constructs the ChatOpenAI client at import time and needs OPENAI_API_KEY present.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time

from dotenv import load_dotenv

load_dotenv()  # must happen before the graph import below

from langchain_core.messages import AIMessageChunk, HumanMessage  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from telegram import Update  # noqa: E402
from telegram.constants import ChatAction  # noqa: E402
from telegram.error import BadRequest  # noqa: E402
from telegram.ext import (  # noqa: E402
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from agent.graph import graph  # noqa: E402

logging.basicConfig(
    format="%(asctime)s %(name)s %(levelname)s %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

# Reuse one async OpenAI client for Whisper transcription across requests.
_openai = AsyncOpenAI()

# How often (seconds) we edit the streaming placeholder message. Telegram rate
# limits edits, so we throttle rather than editing on every token.
_EDIT_INTERVAL_SECONDS = 0.8

_INTRO = (
    "👋 Hi! I'm your student assistant.\n\n"
    "I can look up your Canvas assignments and courses, check your Google "
    "Calendar, and search your Gmail. Just ask me something like:\n"
    "  • \"What's due this week?\"\n"
    "  • \"What's on my calendar this month?\"\n"
    "  • \"Any emails from my lecturer?\"\n\n"
    "You can also send me a voice message and I'll transcribe it."
)


async def _safe_edit(message, text: str) -> None:
    """Edit a message, ignoring the 'not modified' / empty-text errors Telegram raises."""
    text = text.strip()
    if not text:
        return
    try:
        await message.edit_text(text)
    except BadRequest as exc:
        # "Message is not modified" fires when the text hasn't changed since the
        # last edit — harmless during throttled streaming.
        if "not modified" not in str(exc).lower():
            raise


async def _run_agent_streaming(
    text: str, update: Update, context: ContextTypes.DEFAULT_TYPE
) -> None:
    """Send `text` to the agent and stream the reply into a Telegram message.

    Maintains per-chat history in context.chat_data["history"] so conversations
    are multi-turn. Streams agent tokens into a single placeholder message that
    is edited in place on a throttle, then finalized.
    """
    history: list = context.chat_data.setdefault("history", [])
    history.append(HumanMessage(content=text))

    placeholder = await update.message.reply_text("…")
    buffer = ""
    last_edit = 0.0
    final_state: dict = {}

    # stream_mode=["values", "messages"] gives us BOTH: "messages" yields LLM
    # token chunks (for live streaming), "values" yields the full state after
    # each node (so we can persist the final history).
    async for mode, data in graph.astream(
        {"messages": history}, stream_mode=["values", "messages"]
    ):
        if mode == "messages":
            chunk, _meta = data
            # Only stream the model's natural-language answer tokens. The
            # tool-deciding step emits chunks with empty content (just tool
            # calls), which we skip.
            if isinstance(chunk, AIMessageChunk) and chunk.content:
                buffer += chunk.content
                now = time.monotonic()
                if now - last_edit >= _EDIT_INTERVAL_SECONDS:
                    last_edit = now
                    await _safe_edit(placeholder, buffer)
        elif mode == "values":
            final_state = data

    # Final flush of whatever streamed, then persist the authoritative history.
    await _safe_edit(placeholder, buffer or "(no response)")
    if final_state.get("messages"):
        context.chat_data["history"] = final_state["messages"]


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start: introduce the bot and reset the conversation."""
    context.chat_data["history"] = []
    await update.message.reply_text(_INTRO)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Forward any text message to the agent and stream the reply back."""
    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    await _run_agent_streaming(update.message.text, update, context)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Transcribe a voice message with Whisper, then handle it like text."""
    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)

    # Telegram voice notes are OGG/Opus (.oga). Download to a temp file.
    voice = update.message.voice
    tg_file = await context.bot.get_file(voice.file_id)
    with tempfile.NamedTemporaryFile(suffix=".oga", delete=True) as tmp:
        await tg_file.download_to_drive(tmp.name)
        try:
            with open(tmp.name, "rb") as audio:
                transcription = await _openai.audio.transcriptions.create(
                    model="whisper-1", file=audio
                )
        except Exception as exc:  # noqa: BLE001 — surface any Whisper failure to the user
            logger.exception("Whisper transcription failed")
            await update.message.reply_text(
                f"Sorry, I couldn't transcribe that voice message: {exc}"
            )
            return

    transcript = (transcription.text or "").strip()
    if not transcript:
        await update.message.reply_text("I couldn't make out any speech in that message.")
        return

    # Echo what we heard, then answer it as if it were a typed message.
    await update.message.reply_text(f"🎙️ I heard: \"{transcript}\"")
    await _run_agent_streaming(transcript, update, context)


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "TELEGRAM_BOT_TOKEN is not set. Add it to your .env file "
            "(get one from @BotFather on Telegram)."
        )

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

    logger.info("Telegram bot starting (polling)…")
    app.run_polling()


if __name__ == "__main__":
    main()
