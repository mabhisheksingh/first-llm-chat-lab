"""
Run models locally : https://python.langchain.com/docs/how_to/local_llms/
"""
print("Starting Ollama...")
from langchain_ollama import  OllamaLLM
from langchain_ollama import  ChatOllama
from langchain.output_parsers import  CommaSeparatedListOutputParser
from dotenv import load_dotenv
import os


# Load environment variables from the .env file
load_dotenv()

ollama_model_name = os.getenv("OLLAMA_MODEL_NAME")

# Calling ollama
llm = OllamaLLM(model= ollama_model_name)

# Question :
question = "The first man on the moon was ... Let's think step by step";

print("***Simple ollama")
# Simple Ans
response = llm.invoke(question)
print(response)

print("***Streaming ollama")
for chunk in llm.stream(question):
    print(chunk, end="|", flush=True)
print("\n")

# Ollama also includes a chat model wrapper that handles formatting conversation turns:
print("***Chat model**")
chat_model  = ChatOllama(model=ollama_model_name)
response = chat_model.invoke(question)
print(response)

print("***Chat model with output parser**")
parsed = CommaSeparatedListOutputParser()
print(parsed.parse(response.content))



