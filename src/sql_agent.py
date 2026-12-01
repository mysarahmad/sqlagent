"""Text-to-SQL agent packaged as an MLflow ResponsesAgent.

Runs in Model Serving (no spark / dbutils): SQL runs on a SQL warehouse through the Databricks SDK,
the LLM is called through AI Gateway. Credentials come from environment variables
(DATABRICKS_HOST, DATABRICKS_CLIENT_ID, DATABRICKS_CLIENT_SECRET), which Model Serving fills from secrets.
"""
import os
import re
import uuid

import mlflow
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

SYSTEM_PROMPT = """You are a careful data analyst who writes Databricks SQL.
Rules:
- Use only the tables and columns listed below, always with full names catalog.schema.table.
- Return exactly one read-only SELECT query (a WITH ... SELECT is fine).
- Use the business glossary definitions when the question uses those terms.
- Return only the SQL in a ```sql code block, with no explanation.

{metadata}
"""

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|merge|grant|revoke|copy|call|use|set|optimize|vacuum)\b",
    re.IGNORECASE,
)


def extract_sql(content) -> str:
    """Take the final answer (str, or a list of blocks that may include reasoning) and return bare SQL."""
    if isinstance(content, list):
        content = "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") in (None, "text"))
    content = content or ""
    m = re.search(r"```(?:sql)?\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
    sql = m.group(1) if m else content
    return sql.strip().rstrip(";").strip()


def validate_sql(sql: str) -> str:
    """Allow one read-only SELECT. Raise ValueError otherwise. Returns the cleaned SQL."""
    cleaned = re.sub(r"--[^\n]*", " ", sql)
    cleaned = re.sub(r"/\*.*?\*/", " ", cleaned, flags=re.DOTALL).strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("empty SQL")
    if ";" in cleaned:
        raise ValueError("more than one statement")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise ValueError("only SELECT queries are allowed")
    bad = FORBIDDEN.search(cleaned)
    if bad:
        raise ValueError(f"forbidden keyword: {bad.group(1)}")
    return cleaned


_INT_TYPES = {"BYTE", "SHORT", "INT", "LONG"}
_FLOAT_TYPES = {"FLOAT", "DOUBLE", "DECIMAL"}


def _convert(value, type_name):
    if value is None:
        return None
    if type_name in _INT_TYPES:
        return int(value)
    if type_name in _FLOAT_TYPES:
        return float(value)
    return value


def last_user_text(request: ResponsesAgentRequest) -> str:
    for item in reversed(request.input):
        role = getattr(item, "role", None)
        if role == "user":
            content = item.content
            if isinstance(content, str):
                return content
            return "".join(getattr(c, "text", "") or (c.get("text", "") if isinstance(c, dict) else "") for c in content)
    raise ValueError("no user message in request")


def rows_to_markdown(rows, limit=20):
    if not rows:
        return "_no rows_"
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows[:limit]:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if len(rows) > limit:
        lines.append(f"_{len(rows) - limit} more rows not shown_")
    return "\n".join(lines)


class SQLAgent(ResponsesAgent):
    def __init__(self):
        self._w = None
        self._metadata = None

    # ---- configuration (read lazily so importing / logging never touches the network) ----
    @property
    def catalog(self):
        return os.environ.get("UC_CATALOG", "mlops")

    @property
    def schema(self):
        return os.environ.get("UC_SCHEMA", "sql_agent_dev")

    @property
    def llm_model(self):
        return os.environ.get("LLM_MODEL", "system.ai.gpt-oss-120b")

    @property
    def warehouse_id(self):
        return os.environ["SQL_WAREHOUSE_ID"]

    def workspace(self):
        if self._w is None:
            from databricks.sdk import WorkspaceClient

            host = os.environ.get("DATABRICKS_HOST")
            cid, secret = os.environ.get("DATABRICKS_CLIENT_ID"), os.environ.get("DATABRICKS_CLIENT_SECRET")
            if host and cid and secret:
                self._w = WorkspaceClient(host=host, client_id=cid, client_secret=secret)
            else:
                self._w = WorkspaceClient()
        return self._w

    # ---- the three things that touch the outside world (easy to fake in tests) ----
    def run_query(self, sql: str):
        from databricks.sdk.service.sql import StatementState

        w = self.workspace()
        res = w.statement_execution.execute_statement(
            statement=sql, warehouse_id=self.warehouse_id, wait_timeout="30s"
        )
        if res.status.state != StatementState.SUCCEEDED:
            err = res.status.error.message if res.status.error else str(res.status.state)
            raise RuntimeError(err)
        cols = res.manifest.schema.columns
        data = res.result.data_array or []
        names = [c.name for c in cols]
        types = [c.type_name.value if c.type_name else "STRING" for c in cols]
        return [{n: _convert(v, t) for n, v, t in zip(names, row, types)} for row in data]

    def call_llm(self, messages, max_tokens=1500):
        from openai import OpenAI

        w = self.workspace()
        token = w.config.authenticate()["Authorization"].split(" ", 1)[1]
        client = OpenAI(api_key=token, base_url=f"{w.config.host.rstrip('/')}/ai-gateway/mlflow/v1")
        resp = client.chat.completions.create(
            model=self.llm_model, messages=messages, max_tokens=max_tokens, temperature=0
        )
        return resp.choices[0].message.content

    # ---- logic ----
    def get_metadata(self) -> str:
        if self._metadata is None:
            cat, sch = self.catalog, self.schema
            cols = self.run_query(
                f"SELECT table_name, column_name, data_type, comment FROM `{cat}`.information_schema.columns "
                f"WHERE table_schema = '{sch}' AND table_name <> 'business_glossary' "
                f"ORDER BY table_name, ordinal_position"
            )
            tables = {}
            for r in cols:
                tables.setdefault(r["table_name"], []).append(
                    f"  - {r['column_name']} ({r['data_type']}): {r['comment'] or ''}"
                )
            text = [f"Table {cat}.{sch}.{t}\n" + "\n".join(lines) for t, lines in tables.items()]
            gloss = self.run_query(f"SELECT term, definition, sql_hint FROM `{cat}`.`{sch}`.business_glossary")
            text.append(
                "Business glossary:\n"
                + "\n".join(f"  - {g['term']}: {g['definition']}. SQL: {g['sql_hint']}" for g in gloss)
            )
            self._metadata = "\n\n".join(text)
        return self._metadata

    @mlflow.trace(name="sql_agent", span_type="AGENT")
    def answer(self, question: str, max_rows: int = 100, retries: int = 1) -> dict:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(metadata=self.get_metadata())},
            {"role": "user", "content": question},
        ]
        sql, last_error = "", None
        for attempt in range(retries + 1):
            sql = extract_sql(self.call_llm(messages))
            try:
                safe = validate_sql(sql)
                rows = self.run_query(f"SELECT * FROM ({safe}) LIMIT {max_rows}")
                return {"question": question, "sql": safe, "rows": rows, "attempts": attempt + 1, "error": None}
            except Exception as e:  # noqa: BLE001 - any failure is fed back to the model once
                last_error = str(e).splitlines()[0]
                messages += [
                    {"role": "assistant", "content": f"```sql\n{sql}\n```"},
                    {"role": "user", "content": f"That failed: {last_error}. Return a corrected single SELECT query."},
                ]
        return {"question": question, "sql": sql, "rows": [], "attempts": retries + 1, "error": last_error}

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        out = self.answer(last_user_text(request))
        if out["error"]:
            text = f"I could not answer that safely.\n\nReason: {out['error']}\n\nLast SQL tried:\n```sql\n{out['sql']}\n```"
        else:
            text = f"```sql\n{out['sql']}\n```\n\n{rows_to_markdown(out['rows'])}"
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=text, id=str(uuid.uuid4()))],
            custom_outputs={k: out[k] for k in ("sql", "rows", "attempts", "error")},
        )


mlflow.models.set_model(SQLAgent())
