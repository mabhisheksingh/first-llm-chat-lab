"""
main.py: Main entry point for file ingestion and Milvus upload workflow.
"""

import os
import sys
import time

import PyPDF2
from pypdf.errors import PdfReadError, PdfStreamError

from app.ingestion.watcher import start_watching
from app.ingestion.processed_tracker import ProcessedFileTracker
from app.milvus.milvus_utils_langchain import upload_file_in_milvus
from app.utils.logger_util import get_logger, set_base_logger_config

# Add the project root to Python path to resolve imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

set_base_logger_config()
logger = get_logger(__name__)


def is_valid_pdf(file_path):
    """
    Validates a PDF file by attempting to read it using PyPDF2.

    Args:
    file_path (str): The path to the PDF file to validate.

    Returns:
    bool: True if the PDF is valid, False otherwise.
    """
    try:
        with open(file_path, "rb") as f:
            PyPDF2.PdfReader(f)
        return True
    except Exception as e:
        logger.error(f"PDF validation error: {e}")
        return False


def main():
    """
    Main function to process files in the data directory and upload them to Milvus.
    Scans for supported files, loads them, and updates the Milvus collection.
    Handles logging and error reporting for each step.
    """
    # Resolve the absolute path to the data directory
    current_dir = os.path.dirname(__file__)
    data_dir = os.path.abspath(os.path.join(current_dir, "../data"))
    tracker_path = os.path.join(data_dir, "processed.txt")
    tracker = ProcessedFileTracker(tracker_path)

    def my_callback(file_path):
        """
        Callback function to process a single file.

        Args:
        file_path (str): The path to the file to process.

        Returns:
        None
        """
        # Skip files that have already been processed
        if tracker.is_processed(file_path):
            logger.info(f"Skipping already processed file: {file_path}")
            return

        if file_path.lower().endswith(".pdf"):
            if not is_valid_pdf(file_path):
                logger.info(f"Skipping invalid PDF: {file_path}")
                tracker.mark_processed(
                    file_path
                )  # Mark invalid PDFs as processed to avoid retrying
                return

            try:
                logger.info(f"Processing PDF: {file_path}")
                start_time = time.time()
                # Step 2: Update in Milvus
                logger.info("  - Updating Milvus (this may take some time)...")
                update_start = time.time()
                upload_file_in_milvus(file_path)

                update_time = time.time() - update_start
                logger.info(f"  - Milvus updated in {update_time:.2f} seconds")

                # Mark as processed AFTER successful processing
                logger.info(f"Successfully processed file: {file_path}")
                tracker.mark_processed(file_path)
                logger.info(f"Marked as processed: {file_path}")

                total_time = time.time() - start_time
                logger.info(f"Total processing time: {total_time:.2f} seconds")

            except (PdfStreamError, PdfReadError, Exception) as e:
                logger.error(f"Error processing PDF {file_path}: {e}")
                # Mark as processed to prevent repeated attempts that will fail
                tracker.mark_processed(file_path)
                logger.info(f"Marked as processed despite error: {file_path}")
        else:
            # Handle non-PDF files here
            logger.info(f"Processing non-PDF file: {file_path}")
            # TODO: Add your non-PDF file processing logic here
            tracker.mark_processed(file_path)
            logger.info(f"Marked as processed: {file_path}")

    # One-time scan of existing files
    try:
        logger.info("Scanning existing files in data directory...")
        current_files = set()
        total_files = len(
            [
                f
                for f in os.listdir(data_dir)
                if os.path.isfile(os.path.join(data_dir, f))
            ]
        )
        processed_count = 0

        for fname in os.listdir(data_dir):
            fpath = os.path.join(data_dir, fname)
            if os.path.isfile(fpath):
                processed_count += 1
                logger.info(f"Processing file {processed_count}/{total_files}: {fname}")
                my_callback(fpath)
                current_files.add(fpath)

        # Remove processed entries for deleted files
        processed_files = set(tracker._processed)
        deleted_files = processed_files - current_files
        for f in deleted_files:
            tracker.unmark_processed(f)
            logger.info(f"Removed from processed list (file no longer exists): {f}")

        logger.info(f"Finished processing {processed_count} files")
    except FileNotFoundError:
        logger.error(f"Error: Data directory not found: {data_dir}")
        return

    # Start watching for new changes
    logger.info(f"Watching for changes in: {data_dir}")
    start_watching(data_dir, my_callback)


if __name__ == "__main__":
    """
    Script entry point. Runs the main ingestion workflow.
    """
    main()
