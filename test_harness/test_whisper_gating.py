import sys
import os
import httpx
import psycopg2
from dotenv import load_dotenv

# Ensure we can import from workspace roots
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from world_state.spatial_matrix import gate_message, set_character_location, get_character_location, parse_whisper
from world_state.state_router import route_sensory_history
from proxy.monologue_parser import MonologueParser
from database.rag_engine import add_memory, query_memories

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

def run_unit_tests():
    print("--- Running Unit Tests ---")
    
    # 1. Test character locations & spatial gating
    set_character_location("domino", "Cellar")
    set_character_location("luna", "Cellar")
    set_character_location("seamus", "Tavern")
    
    assert get_character_location("domino") == "Cellar"
    assert get_character_location("seamus") == "Tavern"
    
    # Same room normal text
    assert gate_message("domino", "luna", "Hello Luna") == "Hello Luna"
    # Different rooms -> Blackout
    assert gate_message("domino", "seamus", "Hello Seamus") is None
    
    # 2. Test whisper detection and gating
    assert parse_whisper("*whispers to Luna* Secrets...") == "luna"
    assert parse_whisper("(whispering to Luna) Secrets...") == "luna"
    assert parse_whisper("whispers to luna: Secrets...") == "luna"
    assert parse_whisper("Hello world") is None
    
    # Gating whisper to target
    assert gate_message("domino", "luna", "*whispers to Luna* Secrets...") == "*whispers to Luna* Secrets..."
    # Gating whisper to bystander (Rowan is in Cellar too)
    set_character_location("rowan", "Cellar")
    assert gate_message("domino", "rowan", "*whispers to Luna* Secrets...") == "(Muffled whispering...)"
    
    # 3. Test monologue parsing (sliding-window state machine)
    parser = MonologueParser("domino")
    
    # Delete memories from test db first to avoid noise
    conn = psycopg2.connect(DATABASE_URL)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM csa_memory_domino;")
        conn.commit()
    conn.close()
    
    # Process text chunk by chunk
    part1 = parser.process_chunk("Hello world! <ctrl")
    part2 = parser.process_chunk("thinking>I am plotting my escape.</ctrlthinking> Let's go.")
    part3 = parser.finalize()
    
    full_output = part1 + part2 + part3
    print(f"Monologue parser output: '{full_output}'")
    assert "I am plotting my escape" not in full_output
    assert "Hello world!  Let's go." in full_output or "Hello world! Let's go." in full_output
    
    # Check that monologue was committed to database
    memories = query_memories("domino", "escape", limit=5)
    assert len(memories) > 0
    assert "plotting my escape" in memories[0]["content"]
    assert memories[0]["is_monologue"] is True
    
    print("Unit Tests PASSED!")

def run_integration_tests():
    print("\n--- Running Integration Tests ---")
    
    # Test HTTP Endpoints
    proxy_url = "http://localhost:5050"
    
    # 1. Update location
    resp = httpx.post(f"{proxy_url}/location", json={"character_id": "Domino", "room": "Tavern"})
    assert resp.status_code == 200
    resp = httpx.post(f"{proxy_url}/location", json={"character_id": "Rowan", "room": "Tavern"})
    assert resp.status_code == 200
    
    # Check locations
    resp = httpx.get(f"{proxy_url}/location")
    assert resp.status_code == 200
    locs = resp.json()
    assert locs["domino"] == "Tavern"
    assert locs["rowan"] == "Tavern"
    
    # 2. Add memory
    resp = httpx.post(f"{proxy_url}/memory", json={"character_id": "Domino", "content": "I saw a hidden key behind the painting in the Tavern."})
    assert resp.status_code == 200
    
    # 3. Query RAG memories via chat completions
    # We query about the "painting" to trigger the trapdoor memory (distance < 0.35)
    # Since the completions endpoint forwards to the real LLM, we should see it run and complete
    payload = {
        "model": "Domino",
        "messages": [
            {"role": "user", "content": "Tell me about the painting."}
        ],
        "stream": False
    }
    
    print("Sending chat completion request with RAG retrieval...")
    resp = httpx.post(f"{proxy_url}/v1/chat/completions", json=payload, timeout=60.0)
    assert resp.status_code == 200
    result = resp.json()
    
    print("Integration response:", result.get("choices", [{}])[0].get("message", {}).get("content", ""))
    print("Integration Tests PASSED!")

if __name__ == "__main__":
    run_unit_tests()
    run_integration_tests()
    print("\nAll Tests Successfully Passed!")
