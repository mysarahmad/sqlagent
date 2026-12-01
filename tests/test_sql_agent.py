import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import pytest
from mlflow.types.responses import ResponsesAgentRequest
import sql_agent as sa


def test_validate_allows_select():
    assert sa.validate_sql("SELECT 1;") == "SELECT 1"
    assert sa.validate_sql("WITH a AS (SELECT 1 x) SELECT * FROM a").startswith("WITH")


@pytest.mark.parametrize("bad", ["DROP TABLE x", "SELECT 1; DROP TABLE x", "DELETE FROM t",
                                 "INSERT INTO t VALUES (1)", "UPDATE t SET a=1", "", "SELECT 1 -- x\n; DROP TABLE t",
                                 "GRANT ALL ON t TO u"])
def test_validate_blocks(bad):
    with pytest.raises(ValueError):
        sa.validate_sql(bad)


def test_extract_sql():
    assert sa.extract_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert sa.extract_sql([{"type": "reasoning", "text": "hmm"}, {"type": "text", "text": "```sql\nSELECT 2\n```"}]) == "SELECT 2"


class FakeAgent(sa.SQLAgent):
    def __init__(self, replies):
        super().__init__()
        self.replies, self.queries = list(replies), []
        self._metadata = "Table t(a)"

    def call_llm(self, messages, max_tokens=1500):
        return self.replies.pop(0)

    def run_query(self, sql):
        self.queries.append(sql)
        if "bad_col" in sql:
            raise RuntimeError("column bad_col not found")
        return [{"n": 3}]


def req(text):
    return ResponsesAgentRequest(input=[{"role": "user", "content": text}])


def test_happy_path():
    a = FakeAgent(["```sql\nSELECT COUNT(*) n FROM t\n```"])
    r = a.predict(req("how many?"))
    assert r.custom_outputs["rows"] == [{"n": 3}] and r.custom_outputs["attempts"] == 1
    assert a.queries == ["SELECT * FROM (SELECT COUNT(*) n FROM t) LIMIT 100"]


def test_retry_then_success():
    a = FakeAgent(["```sql\nSELECT bad_col FROM t\n```", "```sql\nSELECT COUNT(*) n FROM t\n```"])
    r = a.predict(req("how many?"))
    assert r.custom_outputs["attempts"] == 2 and r.custom_outputs["error"] is None


def test_unsafe_never_reaches_warehouse():
    a = FakeAgent(["```sql\nDELETE FROM t\n```", "```sql\nDROP TABLE t\n```"])
    r = a.predict(req("delete everything"))
    assert r.custom_outputs["error"] and r.custom_outputs["rows"] == []
    assert a.queries == []
