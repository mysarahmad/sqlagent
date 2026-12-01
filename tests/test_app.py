import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
os.environ.setdefault("DATABRICKS_HOST", "https://example.cloud.databricks.com")
os.environ.setdefault("DATABRICKS_TOKEN", "x")
os.environ["SERVING_ENDPOINT_NAME"] = "sql-agent-dev"
from fastapi.testclient import TestClient
import app as appmod

client = TestClient(appmod.app)


def test_health_and_page():
    assert client.get("/health").json() == {"status": "ok"}
    assert "Ask your data" in client.get("/").text


def test_ask_returns_agent_fields(monkeypatch):
    monkeypatch.setattr(appmod, "call_agent", lambda q: {"custom_outputs": {"sql": "SELECT 1", "rows": [{"n": 1}], "attempts": 1, "error": None}})
    r = client.post("/api/ask", json={"question": "how many?"})
    assert r.status_code == 200 and r.json()["rows"] == [{"n": 1}] and r.json()["sql"] == "SELECT 1"


def test_rejects_bad_input():
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 501}).status_code == 422


class FakeCfg:
    host = "example.cloud.databricks.com"

    def authenticate(self):
        return {"Authorization": "Bearer fake"}


def test_endpoint_error_becomes_502(monkeypatch):
    monkeypatch.setattr(appmod, "get_cfg", lambda: FakeCfg())
    class R:
        status_code = 500
        text = "boom"
    monkeypatch.setattr(appmod.requests, "post", lambda *a, **k: R())
    assert client.post("/api/ask", json={"question": "how many?"}).status_code == 502


def test_calls_the_right_url_with_bearer(monkeypatch):
    seen = {}

    class R:
        status_code = 200

        def json(self):
            return {"custom_outputs": {"sql": "SELECT 1", "rows": [], "attempts": 1, "error": None}}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, json=json)
        return R()

    monkeypatch.setattr(appmod, "get_cfg", lambda: FakeCfg())
    monkeypatch.setattr(appmod.requests, "post", fake_post)
    assert client.post("/api/ask", json={"question": "how many?"}).status_code == 200
    assert seen["url"] == "https://example.cloud.databricks.com/serving-endpoints/sql-agent-dev/invocations"
    assert seen["headers"]["Authorization"] == "Bearer fake"
    assert seen["json"] == {"input": [{"role": "user", "content": "how many?"}]}
