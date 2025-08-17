"""
TypeCollectionRegistry: Utility class for mapping file types to embedding models and Milvus collections.
Provides centralized logic for supported types, model names, and collection names.
"""

import os
from typing import Dict, List

from app.utils.logger_util import get_logger

# Generic type to collection mapping
TYPE_COLLECTION_SETS = {
    "docs": {"pdf", "txt", "md"},
    "images": {"jpg", "png"},
    # Add more as needed
}

# Reverse lookup: extension -> doc type (collection)
TYPE_TO_COLLECTION_MAP = {
    fmt: coll for coll, fmts in TYPE_COLLECTION_SETS.items() for fmt in fmts
}

logger = get_logger(__name__)


class TypeCollectionRegistry:
    """
    Registry for mapping file extensions to doc types, doc types to embedding models, and doc types to Milvus collections.
    Provides utility methods to fetch model names, collection names, and supported types.
    """

    _COLLECTION_EMBEDDING_MODEL_MAP = {
        "docs": "sentence-transformers/all-MiniLM-L6-v2",
        "images": "some-image-embedding-model",
        # Add more as needed
    }

    @staticmethod
    def get_doc_type_from_path(file_path: str) -> str:
        """
        Infer the doc type (e.g. 'docs', 'images') from a file path or file name extension.
        Args:
            file_path (str): Path or name of the file.
        Returns:
            str: Doc type if supported.
        Raises:
            ValueError: If the file extension is not supported.
        Example:
            TypeCollectionRegistry.get_doc_type_from_path('file.pdf')  # returns 'docs'
        """
        ext = os.path.splitext(file_path)[1].lower().lstrip(".")
        doc_type = TYPE_TO_COLLECTION_MAP.get(ext)
        if not doc_type:
            logger.error(f"File type not supported: {ext}")
            raise ValueError(f"File type not supported: {ext}")
        return doc_type

    @staticmethod
    def get_model_for_doc_type(doc_type: str) -> str:
        """
        Get the embedding model name for a given doc type.
        Args:
            doc_type (str): Document type (e.g. 'docs').
        Returns:
            str: Model name.
        Raises:
            ValueError: If no model is found for the doc type.
        Example:
            TypeCollectionRegistry.get_model_for_doc_type('docs')
        """
        model_name = TypeCollectionRegistry._COLLECTION_EMBEDDING_MODEL_MAP.get(
            doc_type
        )
        if not model_name:
            raise ValueError(f"No model found for doc type: {doc_type}")
        return model_name

    @staticmethod
    def get_collection_for_type(doc_type: str) -> str:
        """
        Get the Milvus collection name for a given doc type, using environment variables.
        Args:
            doc_type (str): Document type (e.g. 'docs').
        Returns:
            str: Collection name from env variable.
        Raises:
            ValueError: If no env var is set for the doc type.
        Example:
            TypeCollectionRegistry.get_collection_for_type('docs')
        """
        doc_type_to_env = {
            "docs": "MILVUS_COLLECTION_DOCS",
            "images": "MILVUS_COLLECTION_IMAGES",
            "users": "MILVUS_COLLECTION_USERS",
            "logs": "MILVUS_COLLECTION_LOGS",
            "support": "MILVUS_COLLECTION_SUPPORT",
        }
        env_var = doc_type_to_env.get(doc_type.lower())
        if not env_var:
            raise ValueError(f"No collection env var for doc type: {doc_type}")
        val = os.environ.get(env_var)
        if not val:
            raise ValueError(f"Environment variable {env_var} not set")
        return val

    @staticmethod
    def get_supported_types() -> List[str]:
        """
        List all supported file extensions for ingestion.
        Returns:
            List[str]: Supported file extensions (e.g. ['pdf', 'jpg']).
        Example:
            TypeCollectionRegistry.get_supported_types()  # ['pdf', 'txt', ...]
        """
        return list(TYPE_TO_COLLECTION_MAP.keys())
