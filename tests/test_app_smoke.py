"""Живой запуск Streamlit на loopback и пользовательские сценарии через его AppTest."""
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))


class ApplicationSmoke(unittest.TestCase):
    def test_public_navigator_and_private_library_boundaries(self):
        from streamlit.testing.v1 import AppTest
        import rag

        with tempfile.TemporaryDirectory() as home:
            secret = Path(home) / "not-public"
            secret.mkdir()
            (secret / "Личная заметка.txt").write_text("Отдельное тестовое хранилище.", encoding="utf-8")
            store = Path(home) / "should-not-be-created"
            env = {"NAVIGATOR_LOCAL": "0", "NAVIGATOR_ENABLE_OLLAMA": "0",
                   "NAVIGATOR_MATERIALS_DIR": str(secret), "NAVIGATOR_E5_INDEX_DIR": str(store)}
            with patch.dict(os.environ, env), patch.object(rag, "library", side_effect=AssertionError("Cloud read local data")):
                app = AppTest.from_file(str(APP / "app.py"), default_timeout=30).run()
                self.assertFalse(app.exception, list(app.exception))
                app.button(key="home_demo").click().run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertEqual(app.session_state["selected_course"], "20")
                app.checkbox(key="credit_7").check().run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertIn("7", app.session_state["record_done"])
                for section in ("Граф", "База знаний", "Модели", "Помощник"):
                    app.segmented_control(key="page").set_value(section).run()
                    self.assertFalse(app.exception, (section, list(app.exception)))
                    self.assertFalse(app.get("file_uploader"), section)
                    self.assertFalse(app.get("download_button"), section)
                app.radio[0].set_value("Учебные материалы").run()
                self.assertFalse(app.exception, list(app.exception))
                self.assertTrue(any("публичн" in x.value.lower() for x in app.info))
                self.assertFalse(store.exists())

    def test_launcher_starts_real_health_endpoint(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "NAVIGATOR_ENABLE_OLLAMA": "0",
                   "NAVIGATOR_MATERIALS_DIR": str(path / "empty-materials"),
                   "NAVIGATOR_E5_INDEX_DIR": str(path / "index"), "PYTHONUNBUFFERED":"1"}
            options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with tempfile.TemporaryFile() as logs:
                proc = subprocess.Popen([sys.executable, str(APP / "launch.py"), "--no-browser", "--port", str(port)],
                                        cwd=temp, env=env, stdout=logs, stderr=subprocess.STDOUT, **options)
                try:
                    deadline = time.monotonic() + 40
                    while time.monotonic() < deadline:
                        if proc.poll() is not None:
                            break
                        try:
                            with opener.open(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as resp:
                                if resp.status == 200 and resp.read(64).strip() == b"ok":
                                    break
                        except OSError:
                            time.sleep(.15)
                    else:
                        self.fail("Streamlit не ответил за 40 секунд")
                    if proc.poll() is not None:
                        logs.seek(0)
                        self.fail(logs.read().decode(errors="replace")[-4500:])
                    with opener.open(f"http://127.0.0.1:{port}/", timeout=2) as resp:
                        self.assertEqual(resp.status, 200)
                finally:
                    if proc.poll() is None:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                        else:
                            os.killpg(proc.pid, signal.SIGINT)
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            if os.name != "nt":
                                os.killpg(proc.pid, signal.SIGKILL)
                            else:
                                proc.kill()
                            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
