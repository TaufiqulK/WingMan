# eleventest.py
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv
import os
import sounddevice as sd
import soundfile as sf

load_dotenv()

print("Testing ElevenLabs...")

client = ElevenLabs(
    api_key=os.getenv("ELEVENLABS_API_KEY")
)

text = "Hey! I'm WingMan, your AI personal assistant. I'm excited to help you out today!"

print("Generating audio...")

audio = client.text_to_speech.convert(
    text=text,
    voice_id="UgBBYS2sOqTuMpoF3BR0",  # Adam's voice ID
    model_id="eleven_turbo_v2_5"
)

print("Saving audio...")
# Save the audio to a file
with open("wingman_voice.wav", "wb") as f:
    for chunk in audio:
        f.write(chunk)

print("Playing audio...")
data, samplerate = sf.read("wingman_voice.wav")
sd.play(data, samplerate)
sd.wait()

print("✓ ElevenLabs is working! WingMan can speak!")