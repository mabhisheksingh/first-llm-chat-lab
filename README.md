# LLM Chat Lab

A modular, open-source chat lab for experimenting with Large Language Models (LLMs), embeddings, and vector databases. Built for rapid prototyping and research.

## Prerequisites

- **Python 3.8+**
- **Docker** (for Milvus vector DB)
- **Ollama** (for running open-source LLMs locally)
    - Example model: `deepseek-r1:7b` (or any other supported model)
- **Text Embedding Model**
    - Example: `sentence-transformers/all-MiniLM-L6-v2` (or set your preferred embedding model in `.env`)
- **Git**

## Setup

1. **Clone the repository:**
   ```bash
   git clone git@github.com:mabhisheksingh/first-llm-chat-lab.git
   cd first-llm-chat-lab
   ```
2. **Install Python dependencies:**
   - With pip:
     ```bash
     pip install -r requirements.txt
     ```
   - Or with pipenv:
     ```bash
     pipenv install
     ```
3. **Configure Environment:**
   - Copy `examples.env` to `.env` and fill in your secrets/configs:
     ```bash
     cp examples.env .env
     # Edit .env as needed
     ```
   - Set Milvus collection names in `.env`:
     ```env
     MILVUS_COLLECTION_DOCS=org_documents
     MILVUS_COLLECTION_IMAGES=org_images
     MILVUS_COLLECTION_USERS=user_profiles
     MILVUS_COLLECTION_LOGS=activity_logs
     MILVUS_COLLECTION_SUPPORT=support_tickets
     ```

4. **Start Milvus (Vector DB):**
   ```bash
   docker compose -f milvus-standalone-docker-compose.yml up -d
   ```

5. **Run Ollama:**
   - Install Ollama from https://ollama.com/
   - Pull your desired open-source model (e.g. llama3):
     ```bash
     ollama pull llama3
     ollama run llama3
     ```

6. **Run the Application:**
   ```bash
   python app/main.py
   # or use your preferred runner
   ```

## Project Structure & Folder Objectives

Here's how the project is organized so you can quickly find what you need:

| Folder                | Purpose / What's Inside                                                |
|-----------------------|-----------------------------------------------------------------------|
| `app/`                | Main source code (all logic lives here)                                |
| `app/chat/`           | Chat interface and QA logic (handles user queries, LLM responses)      |
| `app/milvus/`         | Milvus DB integration: client, collection, and document management     |
| `app/ingestion/`      | File ingestion, processed file tracking, and directory watching        |
| `app/utils/`          | Utility code, especially TypeCollectionRegistry for embeddings/models  |
| `app/models/`         | (Optional) Custom or fine-tuned models                                |
| `data/`               | Your PDFs, images, and other files to be ingested                     |
| `examples/`           | Example scripts, prompt templates, and workflow demos                 |
| `requirements.txt`    | Python dependencies                                                   |
| `.env`                | Environment config for Milvus, collections, etc.                      |

### How it all fits together

```mermaid
flowchart LR
    D[Data Folder (PDFs, Images)] --> I[Ingestion]
    I --> U[TypeCollectionRegistry (decides model & collection)]
    U --> E[Embeddings]
    E --> M[Milvus (Vector DB)]
    M --> C[Chat/QA]
    C --> User
```

**Typical Flow:**
1. Drop files in `data/`.
2. Ingestion code loads and processes them.
3. The utility registry picks the right embedding model and Milvus collection.
4. Files are embedded and stored in Milvus.
5. Chat/QA logic lets you query your data using LLMs.

This modular design makes it easy to:
- Add new file types or models (update `TypeCollectionRegistry`)
- Swap out Milvus for another vector DB
- Extend chat or QA logic

If you're new, start with `app/main.py` and look at `app/utils/embedding_factory.py` to see how file types, models, and collections are mapped!

## Code Quality & Static Analysis

This project uses several tools to ensure code quality and consistency, similar to Spotless/Sonar for Java/Spring Boot:

- **black**: Auto-formats Python code.
- **isort**: Sorts imports automatically.
- **flake8**: Linting for style and some errors.
- **pylint**: Advanced linting and code smell detection.
- **bandit**: Security static analysis.
- **mypy**: Type checking (Python type hints).

## How to Run

All tools are available via pipenv:

```sh
# Format code with black
pipenv run black .

# Sort imports
pipenv run isort .

# Lint with flake8
pipenv run flake8 .

# Lint with pylint
pipenv run pylint app/

# Security check with bandit
pipenv run bandit -r app/

# Type check with mypy
pipenv run mypy app/
```

You can add these as pre-commit hooks or run them in CI for automated checks.

## Embedding and Collection Utilities

All embedding model and collection lookups are handled by `TypeCollectionRegistry` in `app/utils/embedding_factory.py`.

**Example:**
```python
from app.utils.embedding_factory import TypeCollectionRegistry
from langchain_huggingface import HuggingFaceEmbeddings

file_path = "data/sample.pdf"
doc_type = TypeCollectionRegistry.get_doc_type_from_path(file_path)
model_name = TypeCollectionRegistry.get_model_for_doc_type(doc_type)
embedding_function = HuggingFaceEmbeddings(model_name=model_name)
collection_name = TypeCollectionRegistry.get_collection_for_type(doc_type)
```

## Ingesting PDFs into Milvus

To ingest a PDF:
- Place your PDF in the `data/` directory.
- Run the app (`python app/main.py`).
- The pipeline will:
  - Detect the doc type
  - Load the PDF
  - Use the correct embedding model
  - Insert the document into the correct Milvus collection

## Troubleshooting

- **Circular Import Error:**
  - Do not import objects between `app/chat/qa_client.py` and Milvus modules. Use local instantiation for embedding functions.
- **'str' object has no attribute 'embed_documents':**
  - Always pass a real `HuggingFaceEmbeddings` instance, not just the model name string.
- **File type not supported:**
  - Make sure your file extension is mapped in `TYPE_COLLECTION_SETS` in `embedding_factory.py`.

## License
MIT
