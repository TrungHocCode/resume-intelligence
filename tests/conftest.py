import re
import zlib

import numpy as np
import pytest

EMPTY = {"name": None, "email": None, "phone": None, "education": [], "experience": [],
         "skills": [], "projects": [], "certifications": []}


class FakeLLM:
    """Embeds by word overlap, counts words as tokens, and replays queued chat replies."""

    chat_model = "fake-chat"
    embed_model = "fake-embed"
    ctx_size = 8192
    read_image = None

    def __init__(self):
        self.replies, self.prompts, self.embedded = [], [], []

    def chat_json(self, system, user, schema, max_tokens):
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def embed(self, texts, query=False):
        self.embedded += texts
        vectors = np.full((len(texts), 512), 1e-6, dtype=np.float32)
        for vector, text in zip(vectors, texts):
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word.encode()) % 512] += 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def count_tokens(self, text):
        return len(text.split())


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def record():
    return lambda **fields: {**EMPTY, **fields}
