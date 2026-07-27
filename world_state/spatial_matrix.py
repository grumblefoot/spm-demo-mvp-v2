import re

# In-memory database of character locations
# Default positions: Domino (Cellar), Luna (Cellar), Rowan (Cellar), Seamus (Tavern)
_character_locations = {
    "domino": "Cellar",
    "luna": "Cellar",
    "rowan": "Cellar",
    "seamus": "Tavern"
}

def set_character_location(character_id: str, room: str) -> None:
    _character_locations[character_id.lower().strip()] = room.strip()

def get_character_location(character_id: str) -> str:
    return _character_locations.get(character_id.lower().strip(), "Cellar")

def parse_whisper(text: str) -> str or None:
    """
    Detects if the text contains a whisper indicator, e.g. *whispers to Domino*
    or (whispering to Luna), and returns the target character's name in lowercase.
    """
    if not text:
        return None
    # Matches patterns like *whispers to Domino*, (whispering to Luna), whispers to domino
    match = re.search(r'(?:\*|\(|\[)?whisper\w*\s+(?:to\s+)?(\w+)(?:\*|\)|\])?', text, re.IGNORECASE)
    if match:
        return match.group(1).lower().strip()
    return None

def gate_message(speaker: str, listener: str, text: str) -> str or None:
    """
    Evaluates sensory gating between a speaker and a listener:
    - Same room + normal text -> full text
    - Same room + whisper to target -> full text (to target listener)
    - Same room + whisper to someone else -> degraded murmur (to other same-room listener)
    - Different rooms -> blackout (returns None)
    """
    spk = speaker.lower().strip()
    lis = listener.lower().strip()
    
    if spk == "user":
        spk = "rowan"
    if lis == "user":
        lis = "rowan"
        
    spk_loc = get_character_location(spk)
    lis_loc = get_character_location(lis)
    
    print(f"SPATIAL DEBUG: speaker={speaker} ({spk}) [{spk_loc}], listener={listener} ({lis}) [{lis_loc}]")
    
    if spk_loc != lis_loc:
        # Blackout
        return None
        
    # Same room: check if whisper
    target = parse_whisper(text)
    if target is not None:
        if lis == target:
            # Direct whisper to target
            return text
        else:
            # Degraded murmur for bystander
            return "(Muffled whispering...)"
            
    return text
