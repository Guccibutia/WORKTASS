"""Явная установка или автономная проверка официальных файлов multilingual-e5-small."""

import argparse
from math import isclose, sqrt
from pathlib import Path
import sys
import tempfile
from urllib.request import Request, urlopen

from embeddings import ARTIFACTS, REPOSITORY, REVISION, E5Embedder, model_dir, verify_file


def check(folder: Path) -> None:
    model = E5Embedder(folder)
    query, = model.embed_queries(['Чему учит курс по методам хранения данных?'])
    texts = ['На курсе рассматриваются проектирование реляционных баз данных и запросы SQL.',
             'Баскетболисты вышли на площадку и забросили мяч в кольцо.']
    candidates = model.embed_passages(texts)
    for vector in [query, *candidates]:
        if len(vector) != 384 or not isclose(sqrt(sum(x*x for x in vector)), 1.0, abs_tol=1e-5):
            raise RuntimeError('Размерность или норма вектора E5 не прошла проверку.')
    scores = [sum(a*b for a, b in zip(query, v, strict=True)) for v in candidates]
    if scores[0] <= scores[1]:
        raise RuntimeError(f'На контрольном вопросе нерелевантный фрагмент оказался выше: {scores}.')
    print(f'E5: локальный вывод, 384 признака, нормы 1; SQL {scores[0]:.4f}, баскетбол {scores[1]:.4f}.')


def install(destination: Path) -> None:
    if destination.exists():
        # Повторный запуск ничего не перезаписывает, включая сторонние файлы.
        check(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.e5-install-', dir=destination.parent) as temp:
        folder = Path(temp) / 'model'
        folder.mkdir()
        for name, (size, _) in ARTIFACTS.items():
            url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/onnx/{name}'
            request = Request(url, headers={'User-Agent': 'Academic-Navigator/1.0 (E5 installer)'})
            print(f'Загрузка {name}: {size / 1e6:.1f} МБ', flush=True)
            with urlopen(request, timeout=150) as response, (folder / name).open('xb') as out:
                written = 0
                while chunk := response.read(1024 * 1024):
                    written += len(chunk)
                    if written > size:
                        raise ValueError(f'Размер {name} превышает ожидаемый.')
                    out.write(chunk)
            verify_file(folder / name)
        check(folder)
        if destination.exists():
            raise FileExistsError('Папка появилась во время установки; существующие файлы сохранены.')
        folder.rename(destination)
    print(f'Модель установлена: {destination}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('install', 'check'))
    parser.add_argument('--path', help='Папка локальной модели; по умолчанию NAVIGATOR_E5_PATH или папка профиля.')
    args = parser.parse_args(argv)
    try:
        (install if args.action == 'install' else check)(model_dir(args.path))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'E5: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
