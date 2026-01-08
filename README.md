# WingMan 🤖  
**Multimodal AI Personal Assistant with Vision & Avatar Interface**

WingMan is an advanced AI personal assistant designed to interact like a real human companion.  
It combines **voice**, **vision**, and **context awareness** with an expressive animated avatar to deliver natural, real-time conversations.

Unlike traditional assistants, WingMan observes facial expressions, recognizes visual context (outfits, objects, surroundings), adapts its personality to the user’s tone, and responds through a speaking, expressive digital face.

---

## Overview

WingMan is a multimodal AI assistant that:
- Listens and speaks naturally in real time
- Understands conversational context and emotional cues
- Interprets facial expressions and visual surroundings
- Responds through an animated 3D avatar with synchronized speech and expressions

The goal is to create a **human-like AI companion**, not just a voice assistant.

---

## Features

### 🎙️ Real-Time Voice Interaction (Complete)
- Live microphone input with automatic voice activity detection
- Natural turn-taking without push-to-talk
- Low-latency conversational flow

### 🧠 Conversational Intelligence
- Context-aware dialogue with conversation history
- Adaptive personality (matches user tone, formality, and energy)
- Friendly, supportive, and expressive responses

### 👁️ Computer Vision (In Progress)
- Facial detection and recognition
- Emotion detection from facial expressions
- Outfit, object, and scene recognition
- Environmental awareness to influence responses

### 🧍‍♂️ Animated 3D Avatar (In Progress)
- Real-time lip-sync with generated speech
- Dynamic facial expressions driven by emotion and context
- Fully animated digital face representing WingMan

---

## Tech Stack

**Core**
- Python
- NumPy

**Speech & Audio**
- OpenAI Whisper (Speech-to-Text)
- ElevenLabs Neural TTS
- WebRTC VAD (Voice Activity Detection)
- sounddevice / soundfile

**Conversational AI**
- Anthropic Claude API

**Computer Vision**
- OpenCV
- MediaPipe

**Avatar & Animation**
- 3D avatar system (currently under development)
- Real-time expression and lip-sync pipeline (in progress)

---

## Project Structure

```text
.
├── wingman_live.py        # Main real-time voice interaction loop
├── .env                  # API keys and environment variables
├── requirements.txt      # Python dependencies
└── README.md
