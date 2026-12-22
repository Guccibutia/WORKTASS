"""Ограниченный поиск в локальной модели; фоновый поток не вызывает Streamlit."""

from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from llm import ollama_answer, ollama_model_available

AUTO_CITATION_DEADLINE = 16.0


class LocalCitations:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="local-citation")
        self._slots = BoundedSemaphore(2)

    def submit(self, model, question, records):
        if not records or not self._slots.acquire(blocking=False):
            return None
        try:
            job = self._pool.submit(self._lookup, model, question, records)
        except RuntimeError:
            self._slots.release()
            return None
        job.add_done_callback(lambda _: self._slots.release())
        return job

    @staticmethod
    def _lookup(model, question, records):
        try:
            if not ollama_model_available(model, timeout=.8):
                return None
            return ollama_answer(model, question, records, timeout=14)
        except (OSError, ValueError, TypeError):
            return None
