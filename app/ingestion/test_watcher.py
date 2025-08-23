import os
import time

from app.ingestion import start_watching
from app.ingestion.processed_tracker import ProcessedFileTracker
from app.utils.logger_util import get_logger

logger = get_logger(__name__)

"""
Module for testing the folder watcher functionality.
"""

PROCESSED_FILE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../data/processed.txt")
)
"""
Path to the file tracking processed files.
"""

tracker = ProcessedFileTracker(PROCESSED_FILE)
"""
Instance of ProcessedFileTracker for managing processed files.
"""


def callback_with_tracking(file_path):
    """
    Callback function for processing new files and tracking processed files.

    Args:
        file_path (str): Path to the new file.

    Returns:
        None
    """
    if not tracker.is_processed(file_path):
        logger.info(f"Processing new file: {file_path}")
        # Place your file processing logic here
        tracker.mark_processed(file_path)
    else:
        logger.info(f"Already processed: {file_path}")


def test_callback(file_path):
    """
    Test callback function for verifying folder watcher functionality.

    Args:
        file_path (str): Path to the test file.

    Returns:
        None
    """
    logger.info(f"Test callback triggered for: {file_path}")


def test_folder_watcher():
    """
    Test function for verifying folder watcher functionality.

    Creates a test file, starts the watcher, and waits for the callback to be triggered.

    Returns:
        None
    """
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
    logger.info(f"Watching data folder: {data_dir}")
    # Start the watcher in a separate thread
    import threading

    watcher_thread = threading.Thread(
        target=start_watching, args=(data_dir, callback_with_tracking), daemon=True
    )
    watcher_thread.start()
    # Wait for the watcher to start
    time.sleep(1)
    # Create a file to trigger the callback
    test_file = os.path.join(data_dir, "test.txt")
    with open(test_file, "w") as f:
        f.write("Hello, world!")
    # Wait to ensure the callback is triggered
    time.sleep(2)
    logger.info("Test completed.")
    # Clean up test file
    os.remove(test_file)


if __name__ == "__main__":
    """
    Entry point for running the test_folder_watcher function.
    """
    test_folder_watcher()
