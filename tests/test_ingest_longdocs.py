import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from tooling.ingest_longdocs import infer_topic_for_filename, load_long_docs_for_kb, ingest_long_docs_to_kb


def test_infer_topic_for_filename_maps_training_nutrition_general():
    assert infer_topic_for_filename("基础肌动学.md") == "training"
    assert infer_topic_for_filename("健身营养书.md") == "nutrition"
    assert infer_topic_for_filename("sports_nutrition_guide.md") == "nutrition"
    assert infer_topic_for_filename("biomechanics_notes.txt") == "training"
    assert infer_topic_for_filename("全民健身条例.md") == "general"


def test_load_long_docs_and_ingest_into_kb(tmp_path):
    (tmp_path / "基础肌动学.md").write_text("# 翼状肩胛\n前锯肌无力会导致肩胛骨翼状突起。", encoding="utf-8")
    (tmp_path / "健身营养书.md").write_text("# 蛋白质\n鸡蛋的蛋白质生物价较高。", encoding="utf-8")

    docs = load_long_docs_for_kb(tmp_path)
    assert len(docs) == 2
    by_title = {d["title"]: d for d in docs}
    assert by_title["基础肌动学"]["topic"] == "training"
    assert by_title["健身营养书"]["topic"] == "nutrition"

    recorded = []

    class FakeKB:
        doc_count = 12

        def add_documents(self, items):
            recorded.extend(items)
            return len(items) * 2

        def embedding_status(self):
            return {"provider": "siliconflow", "model": "BAAI/bge-m3", "chunking_strategy": "parent_child"}

    summary = ingest_long_docs_to_kb(FakeKB(), tmp_path, include_default_cards=False)
    assert summary["status"] == "ok"
    assert summary["docs_loaded"] == 2
    assert summary["longdoc_chunks"] == 4
    assert len(recorded) == 2


def test_upload_knowledge_supports_optional_topic_and_rejects_invalid_topic(monkeypatch):
    captured = []

    class FakeKB:
        async def add_documents_async(self, docs):
            captured.extend(docs)
            return len(docs)

        async def doc_count_async(self):
            return len(captured)

    kb = FakeKB()
    fake_tool = SimpleNamespace(handler=kb.add_documents_async)

    class FakeToolMgr:
        _tools = {"knowledge_search": fake_tool}

        def invalidate_cache(self, name):
            return None

    monkeypatch.setattr(api_main, "_tool_manager", FakeToolMgr())
    monkeypatch.setattr(api_main, "_eval_tool_manager", None)

    client = TestClient(api_main.app, raise_server_exceptions=False)
    resp = client.post(
        "/knowledge/upload",
        files={"file": ("基础肌动学.md", "# 翼状肩胛\n前锯肌无力".encode("utf-8"), "text/markdown")},
        data={"topic": "training"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["topic"] == "training"
    assert captured[-1]["topic"] == "training"
    assert captured[-1]["title"] == "基础肌动学"

    bad = client.post(
        "/knowledge/upload",
        files={"file": ("note.md", b"hello", "text/markdown")},
        data={"topic": "invalid_topic"},
    )
    assert bad.status_code == 400
