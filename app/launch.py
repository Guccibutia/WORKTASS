"""Запуск локального приложения и открытие в браузере."""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"


def free_port(requested: int) -> int:
    for port in dict.fromkeys((requested, 0)):
        try:
            with socket.socket() as sock:
                sock.bind((HOST, port))
                return sock.getsockname()[1]
        except OSError:
            pass
    raise OSError("Не удалось выбрать локальный порт.")


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--no-browser", action="store_true")
    cli.add_argument("--port", type=int, default=8501)
    args = cli.parse_args()
    if not 0 <= args.port <= 65535:
        cli.error("--port: допустимые значения от 0 до 65535.")

    print('Запуск информационной системы "Академический навигатор"', flush=True)
    print("Разработчик: Тасс Герман Артемович, группа МБИ-25-1-1 (НИТУ МИСИС)", flush=True)
    try:
        port = free_port(args.port)
        url = f"http://{HOST}:{port}"
        child = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                "--server.address", HOST, "--server.port", str(port),
                "--server.headless", "true",
                "--browser.gatherUsageStats=false",
                "--client.showErrorDetails=none",
                "--logger.level=warning",
                "--logger.hideWelcomeMessage=true",
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "NAVIGATOR_LOCAL": "1",
                "ANONYMIZED_TELEMETRY": "False",
                "ORT_DISABLE_TELEMETRY": "1",
                "NAVIGATOR_ENABLE_OLLAMA": os.getenv("NAVIGATOR_ENABLE_OLLAMA", "1"),
            },
        )
    except OSError as exc:
        print(f"Не удалось запустить приложение: {exc}", file=sys.stderr)
        return 1

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        until = time.monotonic() + 40
        while child.poll() is None and time.monotonic() < until:
            try:
                with opener.open(url + "/_stcore/health", timeout=1) as response:
                    ready = response.status == 200 and response.read(64).strip() == b"ok"
            except OSError:
                ready = False
            if not ready:
                time.sleep(0.2)
                continue

            opened = False
            if not args.no_browser:
                print("Открытие интерфейса в браузере...", flush=True)
                try:
                    opened = webbrowser.open(url)
                except (OSError, webbrowser.Error):
                    pass
            if not opened:
                print(f"Откройте в браузере: {url}", flush=True)
            return child.wait()

        print("Не удалось запустить приложение. Проверьте сообщения выше.", file=sys.stderr)
        return child.poll() or 1
    except KeyboardInterrupt:
        return 0
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
