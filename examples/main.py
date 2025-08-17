from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

from app.chats.chat import chat

if __name__ == "__main__":
    chat()
