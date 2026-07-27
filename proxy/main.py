import os
import json
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Header, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from world_state.state_router import route_sensory_history
from world_state.spatial_matrix import set_character_location, get_character_location
from database.rag_engine import add_memory, query_memories
from proxy.monologue_parser import MonologueParser
from proxy.fifo_queue import FIFOQueue

load_dotenv()

LEMONADE_API_URL = os.getenv("LEMONADE_API_URL", "http://localhost:13305/v1")
ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "Qwen3.6-35B-A3B-MTP-GGUF")

app = FastAPI()
fifo_queue = FIFOQueue()

def extract_character(body: dict, headers: dict) -> str:
    """
    Identifies the active character (Domino, Luna, Seamus) generating the reply.
    """
    # 1. Check header
    char = headers.get("x-character")
    if char:
        c = char.lower().strip()
        if c in ["domino", "luna", "seamus"]:
            return c.capitalize()
            
    # 2. Check model field
    model = body.get("model", "").lower()
    for name in ["domino", "luna", "seamus"]:
        if name in model:
            return name.capitalize()
            
    # 3. Check system prompts or messages
    messages = body.get("messages", [])
    full_text = ""
    for msg in messages:
        content = msg.get("content", "")
        role = msg.get("role", "")
        full_text += f"\n{content}"
        if role == "system":
            for name in ["domino", "luna", "seamus"]:
                if f"you are {name}" in content.lower() or f"write {name}" in content.lower():
                    return name.capitalize()
                    
    # Check occurrences in entire context
    for name in ["domino", "luna", "seamus"]:
        if name in full_text.lower():
            return name.capitalize()
            
    return "Domino"

def format_memories(memories: list[dict]) -> str:
    context = "RECALLED MEMORIES OF PAST EXPERIENCES:\n"
    for mem in memories:
        context += f"- {mem['content']}\n"
    return context

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
        
    headers_dict = {k.lower(): v for k, v in request.headers.items()}
    character = extract_character(body, headers_dict)
    
    history = body.get("messages", [])
    stream = body.get("stream", False)
    
    # Apply sensory filtering (World State Spatial Gating)
    filtered_history = route_sensory_history(character, history)
    
    # Apply Vector RAG memory retrieval
    last_content = ""
    if filtered_history:
        # Find the last user/non-system message to query memories
        for msg in reversed(filtered_history):
            if msg.get("role") != "system":
                last_content = msg.get("content", "")
                break
                
    if last_content:
        memories = query_memories(character, last_content, limit=5)
        # Filter memories with distance < 0.35
        valid_memories = [m for m in memories if m.get("distance", 1.0) < 0.35]
        if valid_memories:
            context = format_memories(valid_memories)
            # Insert memories as a system message at the top of the context
            filtered_history.insert(0, {"role": "system", "content": context})
            
    # Serialize LLM turns using FIFO queue lock
    async def stream_generator():
        parser = MonologueParser(character)
        # Forward request to Lemonade server
        async with httpx.AsyncClient(timeout=120.0) as client:
            # Forward request to Lemonade server with active model and config URL
            forward_body = body.copy()
            forward_body["messages"] = filtered_history
            forward_body["model"] = ACTIVE_MODEL
            
            async with client.stream("POST", LEMONADE_API_URL.rstrip("/") + "/chat/completions", json=forward_body) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            final_text = parser.finalize()
                            if final_text:
                                yield f'data: {json.dumps({"choices": [{"delta": {"content": final_text}}]})}\n\n'
                            yield "data: [DONE]\n\n"
                            break
                        try:
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            content = delta.get("content", "")
                            
                            # Parse monologue through the parser state machine
                            parsed_content = parser.process_chunk(content)
                            if parsed_content:
                                chunk["choices"][0]["delta"]["content"] = parsed_content
                                yield f"data: {json.dumps(chunk)}\n\n"
                        except Exception:
                            # Pass-through unparseable SSE lines
                            yield f"{line}\n\n"

    if stream:
        # Wrap the generator in our execute_stream serializer
        return StreamingResponse(
            fifo_queue.execute_stream(stream_generator),
            media_type="text/event-stream"
        )
    else:
        # Serialized non-streaming execute call
        async def non_stream_call():
            async with httpx.AsyncClient(timeout=120.0) as client:
                forward_body = body.copy()
                forward_body["messages"] = filtered_history
                forward_body["model"] = ACTIVE_MODEL

                resp = await client.post(LEMONADE_API_URL.rstrip("/") + "/chat/completions", json=forward_body)
                result = resp.json()
                
                # Parse monologue
                parser = MonologueParser(character)
                content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
                parsed_content = parser.process_chunk(content) + parser.finalize()
                result["choices"][0]["message"]["content"] = parsed_content
                return JSONResponse(result)
                
        return await fifo_queue.execute(non_stream_call)

@app.post("/location")
async def update_location(request: Request):
    body = await request.json()
    char = body.get("character_id")
    room = body.get("room")
    if not char or not room:
        raise HTTPException(status_code=400, detail="Missing character_id or room")
    set_character_location(char, room)
    return {"status": "ok", "character_id": char, "room": room}

@app.get("/location")
async def get_locations_endpoint():
    # Return locations of all known characters
    locs = {
        "domino": get_character_location("domino"),
        "luna": get_character_location("luna"),
        "rowan": get_character_location("rowan"),
        "seamus": get_character_location("seamus")
    }
    return locs

@app.post("/memory")
async def insert_memory(request: Request):
    body = await request.json()
    char = body.get("character_id")
    content = body.get("content")
    if not char or not content:
        raise HTTPException(status_code=400, detail="Missing character_id or content")
    add_memory(char, content, is_monologue=False)
    return {"status": "ok"}