"""Configuration shared by all commands. No heavy imports."""
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent.parent
DATA = HOME / "data"
API = "https://api.chassidushub.org/v1"
WORK_ID = "rh-v460k9ex"
PILOT_LETTERS = {"1", "2", "19", "25", "61"}
PAGE_SIZE = 100
REQUEST_DELAY = 0.65
REQUEST_TIMEOUT = 45
CHUNK_CHARS = 900
TRANSLATION_MODEL = "facebook/m2m100_418M"
EMBED_MODEL = "BAAI/bge-m3"
DENSE_MIN = 0.62  # Initial threshold; calibrate on reviewed questions.
VERSION = "5.0-python"
