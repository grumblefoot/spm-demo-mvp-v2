import os
from database.rag_engine import add_memory

class MonologueParser:
    def __init__(self, character_id: str):
        self.character_id = character_id.lower().strip()
        self.start_tag = "<thinking>"
        self.end_tag = "</thinking>"
        self.state = "OUTSIDE"  # "OUTSIDE" or "INSIDE"
        self.buffer = ""
        self.monologue_buffer = ""

    def process_chunk(self, text: str) -> str:
        """
        Process an incoming chunk of text character-by-character,
        shifting matching window buffers as necessary.
        """
        output = []
        for char in text:
            if self.state == "OUTSIDE":
                self.buffer += char
                if self.start_tag.startswith(self.buffer):
                    if self.buffer == self.start_tag:
                        self.state = "INSIDE"
                        self.buffer = ""
                else:
                    while self.buffer and not self.start_tag.startswith(self.buffer):
                        output.append(self.buffer[0])
                        self.buffer = self.buffer[1:]
                    if self.buffer == self.start_tag:
                        self.state = "INSIDE"
                        self.buffer = ""
            else:  # INSIDE
                self.buffer += char
                if self.end_tag.startswith(self.buffer):
                    if self.buffer == self.end_tag:
                        if self.monologue_buffer.strip():
                            add_memory(self.character_id, self.monologue_buffer.strip(), is_monologue=True)
                        self.monologue_buffer = ""
                        self.buffer = ""
                        self.state = "OUTSIDE"
                else:
                    while self.buffer and not self.end_tag.startswith(self.buffer):
                        self.monologue_buffer += self.buffer[0]
                        self.buffer = self.buffer[1:]
                    if self.buffer == self.end_tag:
                        if self.monologue_buffer.strip():
                            add_memory(self.character_id, self.monologue_buffer.strip(), is_monologue=True)
                        self.monologue_buffer = ""
                        self.buffer = ""
                        self.state = "OUTSIDE"
        return "".join(output)

    def finalize(self) -> str:
        """
        End of stream handler. Flushes all remaining text and saves
        any unclosed monologue blocks.
        """
        output = []
        if self.state == "OUTSIDE":
            output.append(self.buffer)
            self.buffer = ""
        else:
            content = self.monologue_buffer + self.buffer
            if content.strip():
                add_memory(self.character_id, content.strip(), is_monologue=True)
            self.monologue_buffer = ""
            self.buffer = ""
        return "".join(output)
