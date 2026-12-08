"""Prompt templates. Edit the .txt files, never inline prompts inside experiment files."""
import os

_DIR = os.path.dirname(__file__)
_cache = {}


def load(name):
    if name not in _cache:
        with open(os.path.join(_DIR, name + ".txt"), encoding="utf-8") as f:
            _cache[name] = f.read()
    return _cache[name]
