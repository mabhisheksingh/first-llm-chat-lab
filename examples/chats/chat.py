import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from the .env file
load_dotenv()


def chat():
    """
    Launches a simple terminal-based chat loop using Google Gemini.
    - Loads the Google API key from environment or prompts the user.
    - Initializes the Gemini LLM.
    - Accepts user input and prints the LLM's response until 'exit' or 'quit' is entered.
    """
    api_key = os.getenv("GOOGLE_API_KEY")  # Get API key from environment
    if not api_key:
        api_key = input("Enter your Google Gemini API key: ")  # Prompt if not found
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", google_api_key=api_key
    )  # Initialize Gemini model
    print("Welcome to Gemini Chat! Type 'exit' to quit.")
    while True:
        user_input = input("You: ")  # Get user input
        if user_input.lower() in ("exit", "quit"):  # Exit condition
            break
        response = llm.invoke(user_input)  # Get model response
        print("Gemini:", response)  # Print response


if __name__ == "__main__":
    chat()  # Run the chat app if this file is executed directly
