# claudetest.py
import anthropic
from dotenv import load_dotenv
import os

# Load the API key from .env file
load_dotenv()

print("Testing Claude API...")

# Initialize client
client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

# Test message
message = client.messages.create(
    model="claude-3-5-haiku-20241022",  # Fast and cheap model
    max_tokens=1024,
    messages=[
        {"role": "user", "content": "Introduce yourself as WingMan, an AI personal assistant, in one friendly sentence."}
    ]
)

print(f"\n✓ Claude says: {message.content[0].text}\n")
print("Claude API is working!")
