"""Локальные эмбеддинги E5. Загрузка весов из сети вынесена в setup_e5.py."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
from threading import RLock

from local_privacy import configure

configure()

REPOSITORY = 'intfloat/multilingual-e5-small'
REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
# Только два файла официального FP32-экспорта; формат и версия входят в ключ индекса.
ARTIFACTS = {
    'model.onnx': (470268510, 'ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665'),
    'tokenizer.json': (17082730, '0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39'),
}
_LOAD_LOCK = RLock()


class E5Unavailable(RuntimeError):
    """Локальная установка E5 недоступна или несовместима."""


def model_dir(path=None) -> Path:
    default = Path.home() / '.academic-navigator' / 'models' / f'multilingual-e5-small-{REVISION[:8]}'
    return Path(path or os.environ.get('NAVIGATOR_E5_PATH') or default).expanduser().resolve()


def verify_file(path: Path) -> None:
    size, expected = ARTIFACTS[path.name]
    if path.stat().st_size != size:
        raise E5Unavailable(f'Неполный файл модели: {path.name}.')
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise E5Unavailable(f'Контрольная сумма {path.name} не совпадает с официальной ревизией E5.')


def _signature(folder: Path) -> tuple:
    result = []
    for name, (size, _) in ARTIFACTS.items():
        path = folder / name
        if not path.is_file():
            raise E5Unavailable('E5 не установлена. Для установки: python setup_e5.py install (из папки app).')
        stat = path.stat()
        if stat.st_size != size:
            raise E5Unavailable(f'Файл {name} недокачан или относится к другой версии E5.')
        result.append((stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
    return tuple(result)


@lru_cache(maxsize=1)
def _load(folder: Path, signature: tuple):
    if not configure():
        raise E5Unavailable('ONNX Runtime уже загружен без раннего отключения телеметрии. Перезапустите приложение.')
    from tokenizers import Tokenizer
    import onnxruntime as ort

    for name in ARTIFACTS:
        verify_file(folder / name)
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(os.cpu_count() or 1, 4)
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(str(folder / 'model.onnx'), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    # В tokenizers 1.x конфигурация отделена от скомпилированного токенизатора.
    if hasattr(tokenizer, 'compile'):
        from tokenizers import Padding, Truncation
        tokenizer.truncation = Truncation(max_length=512)
        tokenizer.padding = Padding(pad_id=1, pad_token='<pad>')
        tokenizer = tokenizer.compile()
    else:
        tokenizer.enable_truncation(max_length=512)
        tokenizer.enable_padding(pad_id=1, pad_token='<pad>')
    inputs = tuple(i.name for i in session.get_inputs())
    if not {'input_ids', 'attention_mask'} <= set(inputs) <= {'input_ids', 'attention_mask', 'token_type_ids'}:
        raise E5Unavailable('Сигнатура входа модели не соответствует официальному E5 ONNX.')
    output = next((o for o in session.get_outputs() if len(o.shape) == 3 and o.shape[-1] == 384), None)
    if output is None:
        raise E5Unavailable('Выход модели не содержит 384 признака на токен.')
    return tokenizer, session, inputs, output.name


class E5Embedder:
    dimension = 384
    model_id = f'{REPOSITORY}@{REVISION}:onnx-fp32-mean-l2-v1'

    def __init__(self, model_path=None):
        self.path = model_dir(model_path)
        self._loaded_signature = None
        self._last_failure = None

    def status(self, probe: bool = False) -> dict:
        report = {'model_id': self.model_id, 'dimension': self.dimension, 'path': str(self.path),
                  'loaded': False, 'ready': False, 'state': 'unavailable'}
        try:
            if not configure():
                raise E5Unavailable('ONNX Runtime был загружен до отключения телеметрии. Перезапустите приложение.')
            stamp = _signature(self.path)
            if any(find_spec(module) is None for module in ('tokenizers', 'onnxruntime', 'numpy')):
                raise E5Unavailable('Не установлены зависимости E5. Из папки app выполните uv sync --locked.')
            if probe:
                self.embed_queries(['проверка локальной модели'])
            if self._last_failure and self._last_failure[0] == stamp:
                raise E5Unavailable(self._last_failure[1])
            loaded = self._loaded_signature == stamp
            return {**report, 'ready': True, 'loaded': loaded, 'state': 'ready' if loaded else 'installed',
                    'message': 'E5 готова, локальный вывод работает.' if loaded else
                    'Файлы E5 установлены; вывод проверяется отдельно.'}
        except (E5Unavailable, OSError, ImportError) as exc:
            return {**report, 'message': str(exc)}

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, 'passage: ')

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, 'query: ')

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        if isinstance(texts, str) or not isinstance(texts, (list, tuple)):
            raise ValueError('Ожидается список непустых строк.')
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Пустой текст нельзя индексировать или искать.')
        signature = None
        try:
            signature = _signature(self.path)
            import numpy as np
            with _LOAD_LOCK:
                tokenizer, session, names, output = _load(self.path, signature)
            result = []
            for i in range(0, len(texts), 8):
                tokens = tokenizer.encode_batch([prefix + t.strip() for t in texts[i:i + 8]])
                mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
                data = {'input_ids': np.array([t.ids for t in tokens], dtype=np.int64), 'attention_mask': mask}
                if 'token_type_ids' in names:
                    data['token_type_ids'] = np.array([t.type_ids for t in tokens], dtype=np.int64)
                states = session.run([output], data)[0]
                if states.shape != (*mask.shape, self.dimension):
                    raise E5Unavailable('Размерность выхода E5 не совпадает с размерностью коллекции.')
                # Паддинг не должен менять результат при разной длине текстов в одном пакете.
                selected = np.where(mask[:, :, None].astype(bool), states, np.float32(0))
                pooled = selected.sum(axis=1) / mask.sum(axis=1, keepdims=True).astype('float32')
                norms = np.linalg.norm(pooled, axis=1, keepdims=True)
                if not np.isfinite(norms).all() or (norms <= 1e-12).any():
                    raise E5Unavailable('Модель вернула пустой или нечисловой вектор.')
                result.extend((pooled / norms).tolist())
            self._loaded_signature = signature
            self._last_failure = None
            return result
        except Exception as exc:
            message = str(exc) if isinstance(exc, E5Unavailable) else f'Локальный вывод E5 недоступен: {exc}'
            self._last_failure = (signature, message)
            raise E5Unavailable(message) from exc
