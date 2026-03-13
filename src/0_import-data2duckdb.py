import duckdb
from tqdm import tqdm

con = duckdb.connect("sentiment.duckdb")

con.execute("DROP TABLE IF EXISTS inferences")
con.execute("DROP TABLE IF EXISTS reviews")
con.execute("DROP SEQUENCE IF EXISTS reviews_id_seq")
con.execute("DROP SEQUENCE IF EXISTS inferences_id_seq")

con.execute("CREATE SEQUENCE reviews_id_seq START 1")
con.execute("""
    CREATE TABLE reviews (
        review_id INTEGER PRIMARY KEY,
        text VARCHAR,
        sentiment INTEGER,
        source VARCHAR(50)
    )
""")

tsv_files = [
    ("data/amazon_cells_labelled.txt", "amazon"),
    ("data/imdb_labelled.txt", "imdb"),
    ("data/yelp_labelled.txt", "yelp"),
]

for path, source in tsv_files:
    con.execute(f"""
        INSERT INTO reviews (review_id, text, sentiment, source)
        SELECT nextval('reviews_id_seq'), column0, column1::INTEGER, '{source}'
        FROM read_csv('{path}', delim='\t', header=false)
    """)

con.execute("CREATE SEQUENCE inferences_id_seq START 1")
con.execute("""
    CREATE TABLE inferences (
        inference_id INTEGER PRIMARY KEY,
        review_id INTEGER REFERENCES reviews(review_id),
        prompt_template VARCHAR,
        model VARCHAR,
        sentiment_score VARCHAR,
        explanation VARCHAR,
        mlflow_run_id VARCHAR(50)
    )
""")

# mlflow.set_tracking_uri("http://localhost:5000")
# mlflow.set_experiment("sentiment_inference")

# Inference
MODEL = "qwen3:8b"
PROMPT_TEMPLATE = (
    "You are a sentiment analysis assistant. "
    "Given the following review, respond with:\n"
    "Score: 1 (positive) or 0 (negative)\n"
    "Explanation: a brief reason\n\n"
    "Review: {text}"
)


con.execute("DROP TABLE IF EXISTS inferences")
con.execute("DROP SEQUENCE IF EXISTS inferences_id_seq")

con.execute("CREATE SEQUENCE inferences_id_seq START 1")
con.execute("""
    CREATE TABLE inferences (
        inference_id INTEGER PRIMARY KEY,
        review_id INTEGER REFERENCES reviews(review_id),
        prompt_template VARCHAR,
        model VARCHAR,
        top_token VARCHAR,
        top_logprob FLOAT,
        explanation VARCHAR,
        mlflow_run_id VARCHAR(50)
    )
""")


con.close()
