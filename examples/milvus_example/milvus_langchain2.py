import logging
import os
import sys

from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_ollama import ChatOllama

# Setup loggingexit
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Load environment variables from .env if present
load_dotenv()
milvus_url = os.getenv("MILVUS_URL")
model_name = os.getenv("OLLAMA_MODEL_NAME")

if not milvus_url:
    logger.error("MILVUS_URL not set. Please set it in your .env file.")
    sys.exit(1)
if not model_name:
    logger.error("OLLAMA_MODEL_NAME not set. Please set it in your .env file.")
    sys.exit(1)

logger.info(f"MILVUS_URL : {milvus_url}")
logger.info(f"OLLAMA_MODEL_NAME : {model_name}")

# embedding_function
# embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
embedding_function = HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
client = Milvus(
    collection_name="my_collection",
    embedding_function=embedding_function,
    connection_args={"uri": milvus_url},
    index_params={"index_type": "FLAT", "metric_type": "L2"},
    auto_id=True,  # Recommended: set auto_id=True to avoid warning
)

pdf_path = "./file.pdf"
if not os.path.isfile(pdf_path):
    logger.error(f"PDF file '{pdf_path}' not found. Please provide a valid PDF file.")
    raise FileNotFoundError(
        f"PDF file '{pdf_path}' not found. Please provide a valid PDF file."
    )
loader = PyPDFLoader(pdf_path)
try:
    data = loader.load()
except Exception as e:
    logger.error(f"PDF loading error: {e}")
    data = []

# Add documents to Milvus
try:
    client.add_documents(data)
    logger.info("Documents added to Milvus successfully.")
except Exception as e:
    logger.error(f"Error adding documents to Milvus: {e}")
    sys.exit(1)

# Initialize Ollama
try:
    llm = ChatOllama(
        model=model_name,
        temperature=0.1,
    )
    logger.info("Ollama model initialized.")
except Exception as e:
    logger.error(f"Error initializing Ollama: {e}")
    sys.exit(1)

retriever = client.as_retriever()
qa = RetrievalQA.from_chain_type(
    llm=llm, retriever=retriever, return_source_documents=True
)
query = "What is the objective of this document?"
try:
    response = qa.invoke({"query": query})
    logger.info(f"RESPONSE : {response['result']}")
    logger.info(f"SOURCE DOCUMENTS : {response['source_documents']}")
except Exception as e:
    logger.error(f"Error during QA retrieval: {e}")
    sys.exit(1)

# To address torch/transformers FutureWarning:
# - Update 'transformers' and 'torch' to the latest version using pip.
# - If you control model code, update it to not use 'encoder_attention_mask'.

import readline  # Optional: for better CLI input experience


def main():
    print("\nType your question and press Enter (type 'exit' to quit):")
    while True:
        try:
            user_query = input("\nYour question: ").strip()
            if user_query.lower() in ("exit", "quit"):  # Exit condition
                print("Exiting Q&A. Goodbye!")
                break
            if not user_query:
                print("Please enter a question or type 'exit' to quit.")
                continue
            response = qa.invoke({"query": user_query})
            print(f"\nAnswer: {response['result']}")
            # Optionally show sources:
            # print(f"Sources: {response['source_documents']}")
        except KeyboardInterrupt:
            print("\nExiting Q&A. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
