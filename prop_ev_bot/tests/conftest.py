import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def settings():
    from src import config
    return config.Settings()                       # all defaults: demo, paper, no key
