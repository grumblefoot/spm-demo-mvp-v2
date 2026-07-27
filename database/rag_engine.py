import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import psycopg2
from psycopg2 import pool

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

model = SentenceTransformer(EMBEDDING_MODEL_NAME)

_connection_pool = None

def _get_pool():
    global _connection_pool
    if _connection_pool is None:
        _connection_pool = pool.ThreadedConnectionPool(1, 10, DATABASE_URL)
    return _connection_pool

def add_memory(character_id: str, content: str, is_monologue: bool = False) -> None:
    conn = _get_pool().getconn()
    try:
        embedding = model.encode(content).tolist()
        table_name = f"csa_memory_{character_id}"
        with conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO {table_name} (content, is_monologue, embedding) VALUES (%s, %s, %s)",
                (content, is_monologue, embedding)
            )
            conn.commit()
    finally:
        _get_pool().putconn(conn)

def query_memories(character_id: str, query: str, limit: int = 5) -> list[dict]:
    conn = _get_pool().getconn()
    try:
        query_embedding = model.encode(query).tolist()
        table_name = f"csa_memory_{character_id}"
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT content, is_monologue, created_at, (embedding <=> %s::vector) as distance "
                f"FROM {table_name} "
                f"WHERE (embedding <=> %s::vector) < 0.35 "
                f"ORDER BY distance ASC LIMIT %s",
                (query_embedding, query_embedding, limit)
            )
            rows = cur.fetchall()
            return [
                {
                    "content": row[0],
                    "is_monologue": row[1],
                    "created_at": row[2],
                    "distance": row[3]
                }
                for row in rows
            ]
    finally:
        _get_pool().putconn(conn)