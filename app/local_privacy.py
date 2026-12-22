"""Отключение телеметрии до первого импорта нативного движка."""

import os
import sys

_unsafe_preload = False


def configure() -> bool:
    global _unsafe_preload
    # Изменение переменной не отменяет инициализацию, которая уже произошла.
    if 'onnxruntime' in sys.modules and os.environ.get('ORT_DISABLE_TELEMETRY') != '1':
        _unsafe_preload = True
    os.environ['ORT_DISABLE_TELEMETRY'] = '1'
    os.environ['ANONYMIZED_TELEMETRY'] = 'False'
    return not _unsafe_preload
