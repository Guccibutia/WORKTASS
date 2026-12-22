"""Личный источник выдаётся только в локальном режиме и из проверенной версии."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
import rag
from document_index import DocumentIndex
from test_document_lifecycle import DeterministicFixtureEncoder


class SourceDownload(unittest.TestCase):
    def test_only_local_exact_current_source(self):
        with tempfile.TemporaryDirectory() as temp:
            home=Path(temp)
            idx=DocumentIndex(home/"docs",home/"index",DeterministicFixtureEncoder())
            text=b"Cards are stored in the course register."
            idx.add("Course.txt",text)
            idx.sync()
            row=idx.query("course register")[0]
            with patch.object(rag,"library",return_value=idx),patch.dict(os.environ,{"NAVIGATOR_LOCAL":"0"}):
                with self.assertRaises(PermissionError):
                    rag.source_bytes(row["title"],row["sha256"])
                os.environ["NAVIGATOR_LOCAL"]="1"
                self.assertEqual(rag.source_bytes(row["title"],row["sha256"]),text)
                for name in ("../Course.txt","C:\\Course.txt","Missing.txt"):
                    with self.assertRaises(ValueError):
                        rag.source_bytes(name,row["sha256"])
                with self.assertRaises(ValueError):
                    rag.source_bytes(row["title"],"0"*64)
                (idx.materials/row["title"]).write_bytes(b"Changed.")
                with self.assertRaises(ValueError):
                    rag.source_bytes(row["title"],row["sha256"])
                (idx.materials/row["title"]).unlink()
                with self.assertRaises(ValueError):
                    rag.source_bytes(row["title"],row["sha256"])
