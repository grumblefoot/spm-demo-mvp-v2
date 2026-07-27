from typing import List, Dict
from world_state.spatial_matrix import gate_message

def parse_speaker_and_content(message: Dict[str, str]) -> tuple[str, str]:
    """
    Extracts the speaker's name and actual content from a message dictionary.
    Handles 'name' field and name prefixes in content (e.g., 'Rowan: Hello').
    """
    speaker = message.get("name") or message.get("role") or "system"
    content = message.get("content", "")
    
    if speaker.lower() == "system":
        return "system", content
        
    # Check if content has prefix like "Name: "
    parts = content.split(":", 1)
    if len(parts) == 2:
        potential_name = parts[0].strip()
        # Verify if the potential name matches a known character
        if potential_name.lower() in ["domino", "luna", "seamus", "rowan"]:
            return potential_name, parts[1].strip()
            
    return speaker, content

def route_sensory_history(active_character: str, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Routes and filters conversation history for the active character.
    Removes blacked-out messages and degrades whispers.
    """
    routed_messages = []
    
    for msg in messages:
        role = msg.get("role", "user")
        speaker, content = parse_speaker_and_content(msg)
        
        # System messages are passed through directly
        if role.lower() == "system" or speaker.lower() == "system":
            routed_messages.append(msg)
            continue
            
        # Gate the message content
        gated_content = gate_message(speaker, active_character, content)
        
        if gated_content is None:
            # Blackout: completely omit the message from the context
            continue
            
        new_msg = msg.copy()
        if content != gated_content:
            # If there was a name prefix in content, preserve the prefix format
            orig_content = msg.get("content", "")
            if ":" in orig_content:
                prefix = orig_content.split(":", 1)[0]
                new_msg["content"] = f"{prefix}: {gated_content}"
            else:
                new_msg["content"] = gated_content
                
        routed_messages.append(new_msg)
        
    return routed_messages
