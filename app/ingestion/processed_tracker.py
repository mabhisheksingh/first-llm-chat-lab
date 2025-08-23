import os
from threading import Lock

from app.utils.logger_util import get_logger

logger = get_logger(__name__)


class ProcessedFileTracker:
    """
    Tracks which files have been processed to prevent duplicate work.
    Uses a persistent file and a thread lock for safe concurrent access.
    """

    def __init__(self, processed_file_path):
        """
        Initialize the tracker with the path to the processed files list.
        Args:
            processed_file_path (str): Path to the file storing processed file paths.
        """
        self.processed_file_path = processed_file_path
        self._lock = Lock()
        self._processed = self._load_processed()

    def _load_processed(self):
        """
        Load the set of processed file paths from disk.
        Returns:
            set: Set of processed file paths.
        """
        if not os.path.exists(self.processed_file_path):
            return set()
        with open(self.processed_file_path, "r") as f:
            return set(line.strip() for line in f if line.strip())

    def is_processed(self, file_path):
        """
        Check if a file has already been processed.
        Args:
            file_path (str): File path to check.
        Returns:
            bool: True if processed, False otherwise.
        """
        with self._lock:
            return file_path in self._processed

    def mark_processed(self, file_path):
        """
        Mark a file as processed and persist the change.
        Args:
            file_path (str): File path to mark as processed.
        """
        with self._lock:
            if file_path not in self._processed:
                with open(self.processed_file_path, "a") as f:
                    f.write(file_path + "\n")
                self._processed.add(file_path)

    def unmark_processed(self, file_path):
        """
        Remove a file from the processed set and update the persistent file.
        Args:
            file_path (str): File path to unmark.
        """
        with self._lock:
            if file_path in self._processed:
                self._processed.remove(file_path)
                # Rewrite the processed file
                with open(self.processed_file_path, "w") as f:
                    for path in self._processed:
                        f.write(path + "\n")
