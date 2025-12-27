import os
import tempfile

from gtts import gTTS
from pydub import AudioSegment
import speech_recognition as sr


# ─────────────────────────── TEXT → SPEECH ─────────────────────────── #

def text_to_speech(text: str, lang: str = "en") -> str:
    """
    Convert input text to speech and save as MP3.
    Returns filename of generated audio.
    """
    tts = gTTS(text=text, lang=lang)
    output_file = "response_audio.mp3"
    tts.save(output_file)
    return output_file


# ─────────────────────────── SPEECH → TEXT ─────────────────────────── #

def transcribe(uploaded_audio) -> str:
    """
    Convert raw uploaded audio (streamlit input) to text.
    Uses Google Web Speech API.
    """
    try:
        # Save incoming audio temp .wav
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp:
            path = temp.name
            temp.write(uploaded_audio.read())

        # Convert audio → 16kHz mono for recognizer
        audio = AudioSegment.from_file(path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(path, format="wav")

        # Speech Recognition
        listener = sr.Recognizer()
        with sr.AudioFile(path) as source:
            recording = listener.record(source)

        # Try transcription
        try:
            return listener.recognize_google(recording)

        except sr.UnknownValueError:
            return "Sorry, I could not understand the audio clearly."

        except sr.RequestError:
            return "Speech service unavailable — check connection."

    except Exception:
        return "Audio processing failed."

    finally:
        if os.path.exists(path):
            os.remove(path)
