import os

import requests
from enum import Enum

from huggingface_hub import hf_hub_download, hf_hub_url

HF_TOKEN = os.getenv("HF_TOKEN")

REPO_ID = "MLCommons/unsupervised_peoples_speech"
FILENAME = "vad_results.jsonl"


class AccessType(str, Enum):
    DISK = "disk"
    STREAM = "stream"


class VADContextManager:
    """
    Context manager for looping through VAD results
    Two options included
        1. Looping from locally stored file (AccessType.DISK)
            Faster, requires to download the file to disk (24GB)
        2. Looping from stream obtained through the web (AccessType.STREAM)
            Slower, saves space in disk. Results will be stored afterwards
            when calling `build_vad_index`.
    """

    def __init__(self, access_type: AccessType, location: str = "./data/"):
        self.access_type = AccessType(access_type)
        self.location = location
        self._file = None
        self._response = None

    def __enter__(self):
        if self.access_type == AccessType.DISK:
            filepath = os.path.join(self.location, FILENAME)
            if not os.path.exists(filepath):
                hf_hub_download(
                    repo_id=REPO_ID,
                    repo_type="dataset",
                    filename=FILENAME,
                    local_dir=self.location,
                )
            self._file = open(filepath, "r")
            return self._file

        elif self.access_type == AccessType.STREAM:
            url = hf_hub_url(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=FILENAME,
            )
            headers = {"Authorization": f"Bearer {HF_TOKEN}"}
            self._response = requests.get(url, stream=True, headers=headers)
            self._response.raise_for_status()
            return (line for line in self._response.iter_lines() if line.strip())

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._file is not None:
            self._file.close()
        if self._response is not None:
            self._response.close()
        return False
