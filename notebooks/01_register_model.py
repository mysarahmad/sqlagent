# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Log the SQL agent and register it in Unity Catalog
# MAGIC Takes the agent code in `src/sql_agent.py` (code-based logging), logs it with MLflow and registers it as
# MAGIC `<catalog>.<schema>.sql_agent`. Each run creates a **new version**. Nothing is served here.
# MAGIC
# MAGIC Run order on a new workspace: `setup_data` job (tables) -> this job (model) -> deploy the endpoint.
# MAGIC
# MAGIC Logging runs one real test question, so the tables, the warehouse and the LLM must be reachable
# MAGIC by whoever runs this job.

# COMMAND ----------

# MAGIC %pip install -q "mlflow==3.18.0" openai databricks-sdk

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("catalog", "mlops", "Catalog")
dbutils.widgets.text("schema", "sql_agent_dev", "Schema")
dbutils.widgets.text("warehouse_id", "", "SQL warehouse id")
dbutils.widgets.text("llm_model", "system.ai.gpt-oss-120b", "LLM on AI Gateway")
dbutils.widgets.text("agent_file", "", "Path to src/sql_agent.py (the job fills this)")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
warehouse_id = dbutils.widgets.get("warehouse_id").strip()
llm_model = dbutils.widgets.get("llm_model").strip()
agent_file = dbutils.widgets.get("agent_file").strip()

assert warehouse_id, "warehouse_id is required"
assert agent_file, "agent_file is required (the job passes it)"

model_name = f"{catalog}.{schema}.sql_agent"
print("Registering:", model_name)
print("Agent code :", agent_file)

# COMMAND ----------

import os

import mlflow

# The agent reads these settings from the environment (Model Serving sets the same ones from the bundle)
os.environ["SQL_WAREHOUSE_ID"] = warehouse_id
os.environ["UC_CATALOG"] = catalog
os.environ["UC_SCHEMA"] = schema
os.environ["LLM_MODEL"] = llm_model

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

with mlflow.start_run(run_name="register_sql_agent"):
    info = mlflow.pyfunc.log_model(
        name="agent",
        python_model=agent_file,  # a file path = code-based logging
        input_example={"input": [{"role": "user", "content": "How many customers are there?"}]},
        registered_model_name=model_name,
        pip_requirements=[f"mlflow=={mlflow.__version__}", "openai", "databricks-sdk"],
    )

version = str(info.registered_model_version)
print(f"Registered {model_name} version {version}")

# COMMAND ----------

dbutils.notebook.exit(version)
