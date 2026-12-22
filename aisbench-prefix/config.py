import os
from pathlib import Path
base = Path(__file__).resolve().parent
DATASET_PATH = str(base / "data")
WORK_PATH = str(base / "benchmark")
MODEL_NAME = "dsv4"
MODEL_PATH = "/weights"
HOST_IP = "127.0.0.1"
HOST_PORT = "32153"
URL = ""
API_KEY = ""
DEFAULT_PERFORMANCE_TEST = "default_perf"
OUTPUT_DIR = "./outputs/default"
POD_INFO = [os.environ['P_HOST'] + ":32151"]
