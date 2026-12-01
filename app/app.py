"""FastAPI front end for the text-to-SQL agent.

The browser talks only to this app. The app calls the Model Serving endpoint with its own
service principal (credentials injected by Databricks Apps), so no token is ever in the page or the code.
"""
import os

import requests
from databricks.sdk.core import Config
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="SQL Agent")
_cfg = None


def get_cfg() -> Config:
    """Created on first use so importing the app (and unit tests) never touches the network."""
    global _cfg
    if _cfg is None:
        _cfg = Config()  # picks up DATABRICKS_HOST / CLIENT_ID / CLIENT_SECRET injected by Databricks Apps
    return _cfg


class Question(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


def _host() -> str:
    host = get_cfg().host
    return host if host.startswith("http") else f"https://{host}"


def call_agent(question: str) -> dict:
    endpoint = os.environ["SERVING_ENDPOINT_NAME"]  # filled from the app resource via app.yaml valueFrom
    headers = {**get_cfg().authenticate(), "Content-Type": "application/json"}
    r = requests.post(
        f"{_host()}/serving-endpoints/{endpoint}/invocations",
        headers=headers,
        json={"input": [{"role": "user", "content": question}]},
        timeout=300,  # first call after idle can be slow: the endpoint scales to zero
    )
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"agent endpoint returned {r.status_code}")
    return r.json()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/ask")
def ask(body: Question):
    out = call_agent(body.question.strip()).get("custom_outputs") or {}
    return {
        "sql": out.get("sql"),
        "rows": out.get("rows", []),
        "attempts": out.get("attempts"),
        "error": out.get("error"),
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SQL Agent</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:880px;margin:2rem auto;padding:0 1rem;color:#1b1f23}
 h1{font-size:1.4rem} form{display:flex;gap:.5rem} input{flex:1;padding:.6rem;font-size:1rem}
 button{padding:.6rem 1.1rem;font-size:1rem;cursor:pointer} pre{background:#f3f4f6;padding:.8rem;overflow:auto}
 table{border-collapse:collapse;margin-top:.8rem} td,th{border:1px solid #d0d5db;padding:.35rem .6rem;text-align:left}
 .err{color:#b42318} .muted{color:#667085;font-size:.9rem}
</style></head><body>
<h1>Ask your data</h1>
<p class="muted">Ask a question about customers, orders and products. The agent writes read-only SQL and runs it.</p>
<form id="f"><input id="q" placeholder="e.g. What is the revenue by product category?" required minlength="3" maxlength="500">
<button id="b">Ask</button></form>
<div id="out"></div>
<script>
const f=document.getElementById('f'), out=document.getElementById('out');
f.addEventListener('submit', async e=>{
  e.preventDefault(); out.textContent='Thinking... (the first question after idle can take a minute)';
  const b=document.getElementById('b'); b.disabled=true;
  try{
    const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:document.getElementById('q').value})});
    const d=await r.json(); out.textContent='';
    if(!r.ok){ const p=document.createElement('p'); p.className='err'; p.textContent=d.detail||'Request failed'; out.append(p); return; }
    if(d.error){ const p=document.createElement('p'); p.className='err'; p.textContent='Could not answer: '+d.error; out.append(p); }
    if(d.sql){ const pre=document.createElement('pre'); pre.textContent=d.sql; out.append(pre); }
    if(d.rows&&d.rows.length){
      const t=document.createElement('table'), cols=Object.keys(d.rows[0]);
      const h=t.insertRow(); cols.forEach(c=>{const th=document.createElement('th'); th.textContent=c; h.append(th);});
      d.rows.forEach(row=>{const tr=t.insertRow(); cols.forEach(c=>{tr.insertCell().textContent=row[c];});});
      out.append(t);
    }
  }catch(err){ out.textContent='Network error'; } finally{ b.disabled=false; }
});
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
