# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Setup: sample data + metadata for the Text-to-SQL agent
# MAGIC
# MAGIC Creates (only if missing) a schema with a small sales dataset and a business glossary.
# MAGIC The agent reads the **table/column comments** and the **glossary** to write correct SQL.
# MAGIC
# MAGIC **Safe to re-run:** tables are created with `IF NOT EXISTS` and filled only when empty.
# MAGIC
# MAGIC | Table | What it holds |
# MAGIC | --- | --- |
# MAGIC | `customers` | 200 customers with segment and country |
# MAGIC | `products` | 30 products with category and price |
# MAGIC | `orders` | 2000 orders with date and status |
# MAGIC | `order_items` | order lines (product and quantity) |
# MAGIC | `business_glossary` | business terms and how to compute them in SQL |
# MAGIC
# MAGIC **Parameters** (widgets at the top): `catalog`, `schema`, `grant_to` (optional service principal or group).

# COMMAND ----------

dbutils.widgets.text("catalog", "mlops", "Catalog")
dbutils.widgets.text("schema", "sql_agent_dev", "Schema")
dbutils.widgets.text("grant_to", "", "Grant access to (service principal application ID or group, optional)")

catalog = dbutils.widgets.get("catalog").strip()
schema = dbutils.widgets.get("schema").strip()
grant_to = dbutils.widgets.get("grant_to").strip()
fq = f"`{catalog}`.`{schema}`"
print(f"Target schema: {fq}")

# COMMAND ----------

# MAGIC %md ## 1. Catalog and schema

# COMMAND ----------

try:
    spark.sql(f"CREATE CATALOG IF NOT EXISTS `{catalog}` COMMENT 'MLOps practice catalog'")
    print(f"Catalog ready: {catalog}")
except Exception as e:
    print("CREATE CATALOG failed:", str(e).splitlines()[0])
    print("If the catalog already exists, continuing. Otherwise create it in Catalog Explorer and re-run.")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {fq} COMMENT 'Sample sales data for the Text-to-SQL agent'")

# COMMAND ----------

# MAGIC %md ## 2. Tables (comments on tables and columns are the agent's metadata)

# COMMAND ----------

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.customers (
  customer_id   INT    COMMENT 'Unique customer id',
  customer_name STRING COMMENT 'Customer full name',
  segment       STRING COMMENT 'Customer segment: Consumer, Corporate or SMB',
  country       STRING COMMENT 'Customer country',
  signup_date   DATE   COMMENT 'Date the customer signed up'
) COMMENT 'One row per customer'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.products (
  product_id   INT    COMMENT 'Unique product id',
  product_name STRING COMMENT 'Product name',
  category     STRING COMMENT 'Product category: Software, Hardware, Services or Support',
  unit_price   DOUBLE COMMENT 'Price of one unit in USD'
) COMMENT 'One row per product'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.orders (
  order_id    INT    COMMENT 'Unique order id',
  customer_id INT    COMMENT 'Customer who placed the order (customers.customer_id)',
  order_date  DATE   COMMENT 'Date the order was placed',
  status      STRING COMMENT 'Order status: completed, pending or cancelled'
) COMMENT 'One row per order'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.order_items (
  order_id   INT COMMENT 'Order this line belongs to (orders.order_id)',
  product_id INT COMMENT 'Product sold (products.product_id)',
  quantity   INT COMMENT 'Number of units sold'
) COMMENT 'One row per product line within an order'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.business_glossary (
  term       STRING COMMENT 'Business term',
  definition STRING COMMENT 'What the term means',
  sql_hint   STRING COMMENT 'How to compute it with the tables in this schema'
) COMMENT 'Business terms the SQL agent should use consistently'
""")

# COMMAND ----------

# MAGIC %md ## 3. Data (deterministic, so every run gives the same rows)

# COMMAND ----------

from pyspark.sql import functions as F


def build_frames(spark):
    """Return the DataFrames for each table. Deterministic: no random numbers."""
    customers = (
        spark.range(1, 201).select(
            F.col("id").cast("int").alias("customer_id"),
            F.concat(F.lit("Customer "), F.col("id")).alias("customer_name"),
            F.element_at(F.array(F.lit("Consumer"), F.lit("Corporate"), F.lit("SMB")), (F.col("id") % 3 + 1).cast("int")).alias("segment"),
            F.element_at(F.array(F.lit("USA"), F.lit("India"), F.lit("UK"), F.lit("Germany"), F.lit("Sri Lanka")), (F.col("id") % 5 + 1).cast("int")).alias("country"),
            F.date_add(F.lit("2023-01-01").cast("date"), ((F.col("id") * 7) % 700).cast("int")).alias("signup_date"),
        )
    )
    products = (
        spark.range(1, 31).select(
            F.col("id").cast("int").alias("product_id"),
            F.concat(F.lit("Product "), F.col("id")).alias("product_name"),
            F.element_at(F.array(F.lit("Software"), F.lit("Hardware"), F.lit("Services"), F.lit("Support")), (F.col("id") % 4 + 1).cast("int")).alias("category"),
            F.round(F.lit(10) + (F.col("id") * 37) % 490, 2).cast("double").alias("unit_price"),
        )
    )
    orders = (
        spark.range(1, 2001).select(
            F.col("id").cast("int").alias("order_id"),
            (((F.col("id") * 13) % 200) + 1).cast("int").alias("customer_id"),
            F.date_add(F.lit("2024-01-01").cast("date"), ((F.col("id") * 5) % 365).cast("int")).alias("order_date"),
            F.element_at(F.array(F.lit("completed"), F.lit("completed"), F.lit("completed"), F.lit("pending"), F.lit("cancelled")), (F.col("id") % 5 + 1).cast("int")).alias("status"),
        )
    )
    # each order has 1 to 3 lines
    order_items = (
        spark.range(1, 2001)
        .select(F.col("id").cast("int").alias("order_id"), F.explode(F.sequence(F.lit(0), (F.col("id") % 3).cast("int"))).alias("k"))
        .select(
            "order_id",
            (((F.col("order_id") * 17 + F.col("k") * 11) % 30) + 1).cast("int").alias("product_id"),
            (((F.col("order_id") + F.col("k")) % 5) + 1).cast("int").alias("quantity"),
        )
    )
    glossary_rows = [
        ("revenue", "Money earned from completed orders", "SUM(oi.quantity * p.unit_price) from order_items oi JOIN products p ON p.product_id = oi.product_id JOIN orders o ON o.order_id = oi.order_id WHERE o.status = 'completed'"),
        ("completed order", "An order that was paid and delivered", "orders.status = 'completed'"),
        ("active customer", "A customer with at least one order in the last 90 days", "customers whose customer_id appears in orders with order_date >= date_sub(current_date(), 90)"),
        ("average order value", "Revenue divided by the number of completed orders", "SUM(oi.quantity * p.unit_price) / COUNT(DISTINCT o.order_id) for completed orders"),
        ("top customer", "A customer ranked by revenue", "GROUP BY customer_id, ORDER BY revenue DESC"),
    ]
    glossary = spark.createDataFrame(glossary_rows, "term STRING, definition STRING, sql_hint STRING")
    return {"customers": customers, "products": products, "orders": orders, "order_items": order_items, "business_glossary": glossary}

# COMMAND ----------

frames = build_frames(spark)
for name, df in frames.items():
    table = f"{fq}.{name}"
    if spark.table(table).limit(1).count() == 0:
        df.write.mode("append").saveAsTable(table)
        print(f"loaded  {table}")
    else:
        print(f"skipped {table} (already has data)")

# COMMAND ----------

# MAGIC %md ## 4. Optional: grant access to the service principal (or group)
# MAGIC Use the service principal's **application (client) ID**. Grants that you are not allowed to give are reported, not fatal.

# COMMAND ----------

if grant_to:
    principal = f"`{grant_to}`"
    statements = [
        f"GRANT USE CATALOG ON CATALOG `{catalog}` TO {principal}",
        f"GRANT USE SCHEMA, SELECT ON SCHEMA {fq} TO {principal}",
        f"GRANT CREATE TABLE, CREATE MODEL, CREATE FUNCTION ON SCHEMA {fq} TO {principal}",
    ]
    for stmt in statements:
        try:
            spark.sql(stmt)
            print("OK     ", stmt)
        except Exception as e:
            print("FAILED ", stmt, "->", str(e).splitlines()[0])
else:
    print("grant_to is empty, skipping grants")

# COMMAND ----------

# MAGIC %md ## 5. Check the result

# COMMAND ----------

counts = spark.sql(f"""
SELECT 'customers' AS table_name, COUNT(*) AS row_count FROM {fq}.customers UNION ALL
SELECT 'products', COUNT(*) FROM {fq}.products UNION ALL
SELECT 'orders', COUNT(*) FROM {fq}.orders UNION ALL
SELECT 'order_items', COUNT(*) FROM {fq}.order_items UNION ALL
SELECT 'business_glossary', COUNT(*) FROM {fq}.business_glossary
""")
display(counts)

# COMMAND ----------

# The metadata the agent will read: tables, columns, types and comments
display(spark.sql(f"""
SELECT table_name, column_name, data_type, comment
FROM `{catalog}`.information_schema.columns
WHERE table_schema = '{schema}'
ORDER BY table_name, ordinal_position
"""))

# COMMAND ----------

# A sanity query: revenue by product category (completed orders only)
display(spark.sql(f"""
SELECT p.category, ROUND(SUM(oi.quantity * p.unit_price), 2) AS revenue
FROM {fq}.order_items oi
JOIN {fq}.products p ON p.product_id = oi.product_id
JOIN {fq}.orders o ON o.order_id = oi.order_id
WHERE o.status = 'completed'
GROUP BY p.category
ORDER BY revenue DESC
"""))
