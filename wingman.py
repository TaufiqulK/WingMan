# wingman_live.py
import whisper
from elevenlabs.client import ElevenLabs
import anthropic
from dotenv import load_dotenv
import os
import sounddevice as sd
import soundfile as sf
import numpy as np
import webrtcvad  # Voice Activity Detection
import collections

load_dotenv()

WINGMAN_PERSONALITY = """You are WingMan, a helpful and friendly AI personal assistant. 
You're supportive, observant, and conversational, and occasionally funny, like a friend. 
Keep responses concise and natural, usually 1-3 unless asked for more detail. Your
conversation should reflect my energy, if i talk in a chill way you should too. if i 
am more formal, you should match that. if i use slang or humor, you can too. always be
positive and upbeat. remember to keep it light and fun!"""

print("\n" + "="*50)
print("🎯 WINGMAN - Initializing Live Mode...")
print("="*50 + "\n")

# Initialize systems
print("Loading Whisper...")
whisper_model = whisper.load_model("base")

print("Connecting to Claude AI...")
claude_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

print("Connecting to ElevenLabs...")
elevenlabs_client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"))

print("\n✓ All systems ready!\n")

conversation_history = []

class VoiceDetector:
    """Detects when user is speaking"""
    def __init__(self, sample_rate=16000):
        self.vad = webrtcvad.Vad(2)  # Aggressiveness 0-3, 2 is balanced
        self.sample_rate = sample_rate
        self.frame_duration = 30  # ms
        self.frame_size = int(self.sample_rate * self.frame_duration / 1000)
        
    def is_speech(self, audio_frame):
        """Check if frame contains speech"""
        # Convert float32 to int16 for VAD
        audio_int16 = (audio_frame * 32767).astype(np.int16)
        return self.vad.is_speech(audio_int16.tobytes(), self.sample_rate)

def listen_for_speech(timeout=10):
    """Listen continuously and return audio when speech detected"""
    print("🎤 Listening... (speak naturally, I'll know when you're done)")
    
    sample_rate = 16000
    vad = VoiceDetector(sample_rate)
    
    # Parameters
    frame_duration = 0.03  # 30ms frames
    padding_duration = 0.3  # 300ms of silence = done speaking
    
    frames_per_buffer = int(sample_rate * frame_duration)
    padding_frames = int(padding_duration / frame_duration)
    
    # Buffers
    audio_buffer = []
    speech_frames = []
    silence_counter = 0
    speech_started = False
    
    def audio_callback(indata, frames, time, status):
        nonlocal silence_counter, speech_started
        
        frame = indata[:, 0].copy()
        audio_buffer.append(frame)
        
        # Check if speech
        if vad.is_speech(frame):
            if not speech_started:
                print("🗣️  Detected speech...")
                speech_started = True
            speech_frames.extend(audio_buffer)
            audio_buffer.clear()
            silence_counter = 0
        else:
            if speech_started:
                silence_counter += 1
                audio_buffer.append(frame)
    
    # Start recording
    with sd.InputStream(callback=audio_callback, channels=1, 
                       samplerate=sample_rate, blocksize=frames_per_buffer):
        
        # Wait for speech to start and finish
        import time
        start_time = time.time()
        
        while True:
            time.sleep(0.1)
            
            # Timeout
            if time.time() - start_time > timeout and not speech_started:
                print("⏱️  No speech detected")
                return None
            
            # Done speaking (enough silence after speech)
            if speech_started and silence_counter > padding_frames:
                print("✓ Speech captured")
                break
    
    # Combine all speech frames
    if speech_frames:
        return np.concatenate(speech_frames)
    return None

def transcribe_audio(audio_data, sample_rate=16000):
    """Transcribe audio to text"""
    if audio_data is None:
        return ""
    
    # Save temporarily for Whisper
    sf.write('temp_recording.wav', audio_data, sample_rate)
    result = whisper_model.transcribe('temp_recording.wav')
    return result['text'].strip()

def get_wingman_response(user_text):
    """Get Claude's response with proper conversation continuity"""
    messages = []
    
    # If this is the first message, include personality
    if len(conversation_history) == 0:
        messages.append({
            "role": "user", 
            "content": f"{WINGMAN_PERSONALITY}\n\nUser: {user_text}"
        })
    else:
        # Add full conversation history
        # First exchange includes personality
        first_exchange = conversation_history[0]
        messages.append({
            "role": "user",
            "content": f"{WINGMAN_PERSONALITY}\n\nUser: {first_exchange['user']}"
        })
        messages.append({
            "role": "assistant",
            "content": first_exchange['assistant']
        })
        
        # Add remaining history
        for exchange in conversation_history[1:]:
            messages.append({"role": "user", "content": exchange["user"]})
            messages.append({"role": "assistant", "content": exchange["assistant"]})
        
        # Add current message
        messages.append({"role": "user", "content": user_text})
    
    response = claude_client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=1024,
        messages=messages
    )
    
    return response.content[0].text

def speak(text):
    """Speak using ElevenLabs"""
    print(f"🗣️  WingMan: {text}\n")
    
    audio = elevenlabs_client.text_to_speech.convert(
        text=text,
        voice_id="UgBBYS2sOqTuMpoF3BR0",
        model_id="eleven_turbo_v2_5"
    )
    
    # Play directly from memory (no file saving!)
    audio_bytes = b"".join(audio)
    
    import io
    with io.BytesIO(audio_bytes) as audio_file:
        data, samplerate = sf.read(audio_file)
        sd.play(data, samplerate)
        sd.wait()

# Main loop
if __name__ == "__main__":
    print("="*50)
    print("🎯 WINGMAN - Live Conversation Mode")
    print("="*50 + "\n")
    
    intro = "Hey! I'm WingMan. Just start talking whenever you're ready!"
    speak(intro)
    
    print("💡 Tip: Speak naturally and pause when done. I'll detect it!")
    print("Press Ctrl+C to exit\n")
    
    while True:
        try:
            # Listen for speech
            audio = listen_for_speech(timeout=30)
            
            if audio is None:
                continue
            
            # Transcribe
            user_text = transcribe_audio(audio)
            
            if not user_text or len(user_text) < 3:
                print("❌ Didn't catch that clearly\n")
                continue
            
            print(f"👤 You: {user_text}\n")
            
            # Check for exit
            if any(word in user_text.lower() for word in ['goodbye', 'bye wingman', 'exit', 'quit']):
                goodbye = "See you later! Take care!"
                speak(goodbye)
                break
            
            # Get response
            print("🤔 Thinking...")
            response = get_wingman_response(user_text)
            
            # Save history
            conversation_history.append({
                "user": user_text,
                "assistant": response
            })
            
            if len(conversation_history) > 10:
                conversation_history = conversation_history[-10:]
            
            # Speak
            speak(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 WingMan shutting down...")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")
            continue

    print("\nThanks for chatting! 🎯\n")