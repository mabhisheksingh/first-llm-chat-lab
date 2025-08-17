"""
TypeCollectionRegistry: Utility class to get models and supported collections
"""
from typing import Dict, List
import os

# Generic type to collection mapping
TYPE_COLLECTION_SETS = {
    'docs': {'pdf', 'txt', 'md'},
    'images': {'jpg', 'png'},
    # Add more as needed
}

# Reverse lookup: extension -> doc type (collection)
TYPE_TO_COLLECTION_MAP = {fmt: coll for coll, fmts in TYPE_COLLECTION_SETS.items() for fmt in fmts}

class TypeCollectionRegistry:
    _COLLECTION_EMBEDDING_MODEL_MAP = {
        'docs': 'sentence-transformers/all-MiniLM-L6-v2',
        'images': 'some-image-embedding-model',
        # Add more as needed
    }

    @staticmethod
    def get_doc_type_from_path(file_path: str) -> str:
        """
        Return the doc type (e.g. 'docs', 'images') based on file path or file name extension.
        Logs and raises exception if not supported.
        
        Example:
            TypeCollectionRegistry.get_doc_type_from_path('file.pdf')  # returns 'docs'
            TypeCollectionRegistry.get_doc_type_from_path('image.png') # returns 'images'
        """
        ext = os.path.splitext(file_path)[1].lower().lstrip('.')
        doc_type = TYPE_TO_COLLECTION_MAP.get(ext)
        if not doc_type:
            import logging
            logging.error(f"File type not supported: {ext}")
            raise ValueError(f"File type not supported: {ext}")
        return doc_type

    @staticmethod
    def get_model_for_doc_type(doc_type: str) -> str:
        """
        Return the embedding model name for a given doc type (e.g. 'docs').
        
        Example:
            TypeCollectionRegistry.get_model_for_type('docs')   # returns 'sentence-transformers/all-MiniLM-L6-v2'
            TypeCollectionRegistry.get_model_for_type('images') # returns 'some-image-embedding-model'
        """
        model_name = TypeCollectionRegistry._COLLECTION_EMBEDDING_MODEL_MAP.get(doc_type)
        if not model_name:
            raise ValueError(f"No model found for doc type: {doc_type}")
        return model_name

    @staticmethod
    def get_collection_for_type(doc_type: str) -> str:
        """
        Return the Milvus collection name for a given doc type (e.g. 'docs', 'images'), using env vars.
        
        Example:
            TypeCollectionRegistry.get_collection_for_type('docs')   # returns value of MILVUS_COLLECTION_DOCS
            TypeCollectionRegistry.get_collection_for_type('images') # returns value of MILVUS_COLLECTION_IMAGES
        """
        doc_type_to_env = {
            'docs': 'MILVUS_COLLECTION_DOCS',
            'images': 'MILVUS_COLLECTION_IMAGES',
            'users': 'MILVUS_COLLECTION_USERS',
            'logs': 'MILVUS_COLLECTION_LOGS',
            'support': 'MILVUS_COLLECTION_SUPPORT',
        }
        env_var = doc_type_to_env.get(doc_type.lower())
        if not env_var:
            raise ValueError(f"No collection env var for doc type: {doc_type}")
        import os
        val = os.environ.get(env_var)
        if not val:
            raise ValueError(f"Environment variable {env_var} not set")
        return val

    @staticmethod
    def get_supported_types() -> List[str]:
        """
        Return all supported file extensions.
        
        Example:
            TypeCollectionRegistry.get_supported_types()  # returns ['pdf', 'txt', 'md', 'jpg', 'png']
        """
        return list(TYPE_TO_COLLECTION_MAP.keys())
