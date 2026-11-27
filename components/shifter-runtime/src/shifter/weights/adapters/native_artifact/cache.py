"""Private prepared-cache naming; portable model containers are unaffected."""
from pathlib import Path

CACHE_NAME = 'weights.cache'


def prepared_artifact(directory):
    return Path(directory) / CACHE_NAME
