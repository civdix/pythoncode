"""
Astronaut Companion Avatar (Talking Tom–style) — FINAL BUILD
===========================================================
Single-file Python app with:
- Offline STT: **Whisper** (faster-whisper) → **Vosk** → Google fallback
- TTS: **pyttsx3** (offline)
- Sentiment: **Transformers** (DistilBERT)
- Facial emotion: **FER + OpenCV** (optional toggle)
- Mission event shaping: EVA / Comm‑Delay / High‑Workload / Sleep‑Restriction
- Daily reports + CSV logs + alert rules
- WebSocket bridge for Unity/Unreal avatar front‑ends
Install (choose what you need):
    pip install speechrecognition pyttsx3 transformers torch sounddevice scipy numpy
    pip install vosk opencv-python fer websockets faster-whisper
Linux note: you may need `sudo apt install espeak ffmpeg`.
Models:
- Vosk: unzip "vosk-model-small-en-us-0.15" into project or set VOSK_MODEL_DIR
- Whisper: set WHISPER_MODEL_SIZE (tiny.en/base.en/small.en/…) and WHISPER_DEVICE (cpu/cuda)
Run:
    python astronaut_companion.py
"""
import os
import csv
import json
import time
import queue
import threading
import asyncio
from collections import deque
from datetime import datetime, date, timedelta
from dataclasses import dataclass
from typing import Optional
import tempfile
import wave

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

# Audio + AI
import pyttsx3
import speech_recognition as sr
from transformers import pipeline

# Optional deps
try:
    import cv2  # OpenCV
except Exception:
    cv2 = None

try:
    from fer import FER  # Facial Emotion Recognition
except Exception:
    FER = None

try:
    from vosk import Model as VoskModel, KaldiRecognizer
    import sounddevice as sd
    import numpy as np
except Exception:
    VoskModel = None

try:
    from faster_whisper import WhisperModel
except Exception:
    WhisperModel = None

try:
    import websockets
except Exception:
    websockets = None

# ------------------------------
# Config
# ------------------------------
LOG_PATH = "companion_logs.csv"
DAILY_ROLLUP_PATH = "companion_daily.csv"
ALERT_PATH = "companion_alerts.jsonl"
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
MOUTH_ANIM_RATE_HZ = 14
SMOOTHING_ALPHA = 0.35  # EMA smoothing for mood

VOSK_MODEL_DIR = os.environ.get("VOSK_MODEL_DIR", "vosk-model-small-en-us-0.15")
REC_SAMPLE_RATE = 16000
REC_BLOCK_SECS = 5

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base.en")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")

WS_HOST = os.environ.get("WS_HOST", "127.0.0.1")
WS_PORT = int(os.environ.get("WS_PORT", "8765"))


@dataclass
class MoodPoint:
    ts: str
    text: str
    label: str
    score: float
    child_mode: bool
    face_emotion: Optional[str]
    mission_event: str


class CompanionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Astronaut Companion — Final Build")
        self.root.geometry("980x720")
        self.root.minsize(900, 660)

        # State
        self.child_mode = tk.BooleanVar(value=True)
        self.face_mode = tk.BooleanVar(value=False)
        self.listening = False
        self.speaking = False
        self.tts_queue = queue.Queue()
        self.mission_event = tk.StringVar(value="None")
        self.stt_mode = tk.StringVar(value="Auto (Whisper→Vosk→Google)")
        self.mood_ema = 0.5
        self.last_face_emotion: Optional[str] = None

        # TTS
        self.engine = pyttsx3.init()
        rate = self.engine.getProperty('rate')
        self.engine.setProperty('rate', int(rate * 0.9))
        self.engine.setProperty('volume', 1.0)

        # STT (Google fallback recognizer)
        self.recognizer = sr.Recognizer()
        self.recognizer.dynamic_energy_threshold = True

        # Whisper (lazy)
        self._whisper_model = None

        # Sentiment
        self.sentiment = pipeline("sentiment-analysis", model=SENTIMENT_MODEL)

        # Facial emotion
        self.detector = FER(mtcnn=False) if FER else None
        self.cap = None

        # Alerts
        self.alert_mgr = AlertManager()

        # UI
        self._build_ui()

        # TTS worker
        threading.Thread(target=self._tts_worker, daemon=True).start()

        # Logs
        self._init_logs()

        # WebSocket bridge
        self.ws_bridge = None
        if websockets is not None:
            self.ws_bridge = WSBridge()
            self.ws_bridge.start()

    # ------------------------------ UI ------------------------------
    def _build_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill=tk.X, padx=12, pady=8)

        ttk.Checkbutton(top, text="Child-friendly mode", variable=self.child_mode).pack(side=tk.LEFT)
        ttk.Checkbutton(top, text="Use Face Emotion (webcam)", variable=self.face_mode, command=self._toggle_face).pack(side=tk.LEFT, padx=(8,0))

        ttk.Label(top, text="Mission Event:").pack(side=tk.LEFT, padx=(12,4))
        ttk.Combobox(top, textvariable=self.mission_event, values=["None","EVA","Comm-Delay","High-Workload","Sleep-Restriction"], width=18, state="readonly").pack(side=tk.LEFT)

        ttk.Label(top, text="STT:").pack(side=tk.LEFT, padx=(12,4))
        ttk.Combobox(top, textvariable=self.stt_mode, values=["Auto (Whisper→Vosk→Google)", "Whisper", "Vosk", "Google"], width=26, state="readonly").pack(side=tk.LEFT)

        self.listen_btn = ttk.Button(top, text="🎤 Talk", command=self.on_listen_clicked)
        self.listen_btn.pack(side=tk.LEFT, padx=6)
        self.respond_btn = ttk.Button(top, text="💬 Respond", command=self.on_text_respond)
        self.respond_btn.pack(side=tk.LEFT, padx=6)
        self.stop_btn = ttk.Button(top, text="⏹ Stop Speaking", command=self.stop_speaking)
        self.stop_btn.pack(side=tk.LEFT, padx=6)
        self.report_btn = ttk.Button(top, text="📊 Save Daily Summary", command=self.save_daily_summary)
        self.report_btn.pack(side=tk.LEFT, padx=6)
        self.export_btn = ttk.Button(top, text="💾 Export Logs", command=self.export_logs)
        self.export_btn.pack(side=tk.LEFT, padx=6)

        self.canvas = tk.Canvas(self.root, bg="#0c1020", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)
        self._draw_avatar()

        bottom = ttk.Frame(self.root)
        bottom.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.input_var = tk.StringVar()
        ttk.Label(bottom, text="Type message (fallback w/o mic):").pack(anchor=tk.W)
        entry = ttk.Entry(bottom, textvariable=self.input_var)
        entry.pack(fill=tk.X)

        self.transcript = tk.Text(self.root, height=10)
        self.transcript.pack(fill=tk.BOTH, padx=12, pady=(0, 12))
        self._append_transcript("System", f"Ready. WS bridge: ws://{WS_HOST}:{WS_PORT} (if websockets installed).")

    def _draw_avatar(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width() or 900
        h = self.canvas.winfo_height() or 420
        cx, cy = w // 2, h // 2
        face_r = min(w, h) // 3
        self.face = self.canvas.create_oval(cx - face_r, cy - face_r, cx + face_r, cy + face_r, fill="#1f2a44", outline="#7aa2ff", width=3)
        eye_dx = int(face_r * 0.45)
        eye_y = cy - int(face_r * 0.3)
        eye_r = int(face_r * 0.12)
        self.left_eye = self.canvas.create_oval(cx - eye_dx - eye_r, eye_y - eye_r, cx - eye_dx + eye_r, eye_y + eye_r, fill="#eef2ff", outline="")
        self.right_eye = self.canvas.create_oval(cx + eye_dx - eye_r, eye_y - eye_r, cx + eye_dx + eye_r, eye_y + eye_r, fill="#eef2ff", outline="")
        pupil_r = int(eye_r * 0.5)
        self.left_pupil = self.canvas.create_oval(cx - eye_dx - pupil_r, eye_y - pupil_r, cx - eye_dx + pupil_r, eye_y + pupil_r, fill="#1a2238", outline="")
        self.right_pupil = self.canvas.create_oval(cx + eye_dx - pupil_r, eye_y - pupil_r, cx + eye_dx + pupil_r, eye_y + pupil_r, fill="#1a2238", outline="")
        mouth_w = int(face_r * 0.9)
        self.mouth_top = cy + int(face_r * 0.2)
        self.mouth_height_closed = 6
        self.mouth_height_open = int(face_r * 0.25)
        self.mouth_rect = self.canvas.create_rectangle(cx - mouth_w // 2, self.mouth_top, cx + mouth_w // 2, self.mouth_top + self.mouth_height_closed, fill="#e25578", outline="")
        self.name_text = self.canvas.create_text(cx, cy - face_r - 24, text="Companion", fill="#c7d2fe", font=("Segoe UI", 16, "bold"))

    # ------------------------------ Logs / Reports ------------------------------
    def _init_logs(self):
        if not os.path.exists(LOG_PATH):
            with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["timestamp","text","sentiment_label","sentiment_score","child_mode","face_emotion","mission_event"]) 
        if not os.path.exists(DAILY_ROLLUP_PATH):
            with open(DAILY_ROLLUP_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["date","count","avg_sentiment","pct_negative","pct_positive","top_face_emotion"]) 

    def _log_point(self, mp: MoodPoint):
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([mp.ts, mp.text, mp.label, f"{mp.score:.4f}", str(mp.child_mode), mp.face_emotion or "", mp.mission_event])

    def save_daily_summary(self):
        try:
            rows = []
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    rows.append(row)
            today = date.today().isoformat()
            todays = [x for x in rows if x["timestamp"].startswith(today)]
            if not todays:
                messagebox.showinfo("Summary", "No entries for today yet.")
                return
            from collections import Counter
            cnt = len(todays)
            sent_vals, pos, neg, face_emotions = [], 0, 0, []
            for x in todays:
                try:
                    s = float(x["sentiment_score"]) if x["sentiment_score"] else 0.5
                except Exception:
                    s = 0.5
                sent_vals.append(s)
                lbl = (x["sentiment_label"] or "").upper()
                if lbl == "POSITIVE": pos += 1
                if lbl == "NEGATIVE": neg += 1
                if x["face_emotion"]:
                    face_emotions.append(x["face_emotion"]) 
            avg_sent = sum(sent_vals)/max(1,len(sent_vals))
            pct_pos = round(100*pos/max(1,cnt),1)
            pct_neg = round(100*neg/max(1,cnt),1)
            top_face = Counter(face_emotions).most_common(1)[0][0] if face_emotions else ""
            with open(DAILY_ROLLUP_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([today, cnt, round(avg_sent,3), pct_neg, pct_pos, top_face])
            summary = {
                "date": today,
                "entries": cnt,
                "avg_sentiment": round(avg_sent,3),
                "percent_positive": pct_pos,
                "percent_negative": pct_neg,
                "top_face_emotion": top_face,
            }
            path = filedialog.asksaveasfilename(defaultextension=".json", initialfile=f"summary_{today}.json")
            if path:
                with open(path, "w", encoding="utf-8") as jf:
                    json.dump(summary, jf, indent=2)
            messagebox.showinfo("Summary", f"Saved daily summary. JSON: {os.path.basename(path) if path else 'skipped'}")
        except Exception as e:
            messagebox.showerror("Summary error", str(e))

    def export_logs(self):
        try:
            path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="companion_logs_export.csv")
            if path:
                with open(LOG_PATH, "r", encoding="utf-8") as src, open(path, "w", encoding="utf-8") as dst:
                    dst.write(src.read())
                messagebox.showinfo("Export", "Logs exported successfully.")
        except Exception as e:
            messagebox.showerror("Export error", str(e))

    # ------------------------------ Face Emotion ------------------------------
    def _toggle_face(self):
        if not self.face_mode.get():
            self._release_camera()
            return
        if FER is None or cv2 is None:
            messagebox.showwarning("Face Emotion", "Install opencv-python and fer to enable face emotion.")
            self.face_mode.set(False)
            return
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise RuntimeError("Webcam not available")
            threading.Thread(target=self._face_loop, daemon=True).start()
        except Exception as e:
            self.face_mode.set(False)
            messagebox.showerror("Webcam", str(e))

    def _release_camera(self):
        try:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        except Exception:
            pass

    def _face_loop(self):
        while self.face_mode.get() and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                break
            try:
                result = self.detector.detect_emotions(frame)
                if result:
                    emotions = result[0]['emotions']
                    dom = max(emotions, key=emotions.get)
                    self.last_face_emotion = dom
                else:
                    self.last_face_emotion = None
            except Exception:
                self.last_face_emotion = None
            time.sleep(0.25)

    # ------------------------------ STT ------------------------------
    def _have_vosk(self) -> bool:
        return VoskModel is not None and os.path.isdir(VOSK_MODEL_DIR)

    def _load_whisper(self):
        if WhisperModel is None:
            raise RuntimeError("Install faster-whisper to use Whisper STT")
        if self._whisper_model is None:
            self._append_transcript("System", f"Loading Whisper model {WHISPER_MODEL_SIZE} on {WHISPER_DEVICE}…")
            self._whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device=WHISPER_DEVICE)
        return self._whisper_model

    def stt_listen(self) -> str:
        """Try selected STT; Auto = Whisper→Vosk→Google."""
        mode = self.stt_mode.get()
        modes = (["Whisper","Vosk","Google"] if mode.startswith("Auto") else [mode])
        last_err = None
        for m in modes:
            try:
                if m == "Whisper":
                    model = self._load_whisper()
                    self._append_transcript("System", "(Whisper) Listening offline…")
                    # record 16k mono int16
                    if sd is None:
                        raise RuntimeError("sounddevice not available for recording")
                    sd.default.samplerate = REC_SAMPLE_RATE
                    sd.default.channels = 1
                    audio = sd.rec(int(REC_BLOCK_SECS*REC_SAMPLE_RATE), dtype='int16')
                    sd.wait()
                    # write to temp wav
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
                        tmp_path = tmp.name
                    with wave.open(tmp_path, 'wb') as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(REC_SAMPLE_RATE)
                        wf.writeframes(audio.tobytes())
                    segments, info = model.transcribe(tmp_path, language="en", beam_size=1)
                    text = " ".join([s.text for s in segments]).strip()
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass
                    if text:
                        return text
                elif m == "Vosk":
                    if self._have_vosk():
                        model = VoskModel(VOSK_MODEL_DIR)
                        self._append_transcript("System", "(Vosk) Listening offline…")
                        sd.default.samplerate = REC_SAMPLE_RATE
                        sd.default.channels = 1
                        audio = sd.rec(int(REC_BLOCK_SECS*REC_SAMPLE_RATE), dtype='int16')
                        sd.wait()
                        rec = KaldiRecognizer(model, REC_SAMPLE_RATE)
                        rec.AcceptWaveform(audio.tobytes())
                        res = json.loads(rec.Result())
                        text = res.get('text','').strip()
                        if text:
                            return text
                    else:
                        raise RuntimeError("Vosk model not found")
                else:  # Google
                    with sr.Microphone() as source:
                        self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                        audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=15)
                    return self.recognizer.recognize_google(audio)
            except Exception as e:
                last_err = e
                continue
        if last_err:
            raise last_err
        return ""

    # ------------------------------ Dialogue ------------------------------
    def generate_reply(self, user_text: str) -> str:
        try:
            res = self.sentiment(user_text)[0]
            label = res["label"].upper()
            score = float(res["score"])
        except Exception:
            label, score = "NEUTRAL", 0.5

        # Broadcast mood
        if self.ws_bridge:
            self.ws_bridge.enqueue({"type":"mood","label":label,"score":score,"face_emotion":self.last_face_emotion})

        # Smooth mood
        target = 1.0 if label == "POSITIVE" else (0.0 if label == "NEGATIVE" else 0.5)
        self.mood_ema = (1 - SMOOTHING_ALPHA) * self.mood_ema + SMOOTHING_ALPHA * target

        # Merge face emotion
        merged_label = label
        if self.last_face_emotion in {"sad","angry","fear","disgust"} and label == "NEUTRAL":
            merged_label = "NEGATIVE"
        if self.last_face_emotion in {"happy","surprise"} and label == "NEUTRAL":
            merged_label = "POSITIVE"

        event = self.mission_event.get()
        tone_prefix = {
            "None": "",
            "EVA": "[EVA-support] ",
            "Comm-Delay": "[Comm-Delay coping] ",
            "High-Workload": "[Pacing & focus] ",
            "Sleep-Restriction": "[Low-sleep care] ",
        }.get(event, "")

        child = self.child_mode.get()
        if merged_label == "NEGATIVE":
            replies = [
                "I’m here with you. Let’s take three slow breaths together.",
                "Sounds tough. Want a light story or a silly space joke?",
                "Thanks for sharing. Rate your stress 0–10 and I’ll adapt your plan.",
            ] if child else [
                "Acknowledged. Let’s run a 60‑sec grounding: 5 things you see, 4 touch, 3 hear, 2 smell, 1 taste.",
                "I detect strain. I’ll suggest a short pause and hydration check.",
                "Logging this for trend analysis; I’ll lower cognitive load prompts.",
            ]
        elif merged_label == "POSITIVE":
            replies = [
                "Love that energy! Want a mini game or a fun fact?",
                "Great vibe! After this task, mini celebration?",
                "Woohoo! Shall I queue upbeat music for workout?",
            ] if child else [
                "Excellent. We can pivot to a focus sprint with gentle pacing.",
                "Noted. I’ll keep prompts playful and light.",
                "Great to hear. Want a quick gratitude check?",
            ]
        else:
            replies = [
                "I’m listening. Want to talk more or try a memory game?",
                "I’m here. Shall we do a space stretch routine?",
                "Want me to check your hydration and sleep plan?",
            ] if child else [
                "Copy. We can explore more or do a 2‑minute breathing exercise.",
                "Understood. I can share mission updates or quiet mode.",
                "Noted. Log this as neutral?",
            ]

        if self.mood_ema < 0.25:
            chosen = replies[0]
        elif self.mood_ema > 0.75 and len(replies) > 1:
            chosen = replies[1]
        else:
            chosen = replies[0]

        if event == "Comm-Delay":
            chosen += " I’ll speak slower and repeat key points to ease delayed comms."
        elif event == "High-Workload":
            chosen += " Suggesting 25‑min focus, 5‑min rest cadence."
        elif event == "Sleep-Restriction":
            chosen += " Let’s keep lights dim and cues calm; micro‑nap if feasible."
        elif event == "EVA":
            chosen += " EVA tip: steady breathing, confirm tool checklist, and hydrate."

        return tone_prefix + chosen

    # ------------------------------ TTS / Avatar ------------------------------
    def say(self, text: str):
        self.tts_queue.put(text)

    def stop_speaking(self):
        try:
            self.engine.stop()
            self.speaking = False
        except Exception:
            pass

    def _tts_worker(self):
        while True:
            text = self.tts_queue.get()
            if text is None:
                break
            self._speak_with_animation(text)

    def _speak_with_animation(self, text: str):
        self.speaking = True
        def run_tts():
            self.engine.say(text)
            self.engine.runAndWait()
            self.speaking = False
        threading.Thread(target=run_tts, daemon=True).start()
        self._animate_mouth()
        # Broadcast transcript for avatar lip‑sync
        if self.ws_bridge:
            self.ws_bridge.enqueue({"type":"transcript","role":"companion","text":text})

    def _animate_mouth(self):
        if not self.speaking:
            self._set_mouth_height(self.mouth_height_closed)
            return
        current = self.canvas.coords(self.mouth_rect)
        height = current[3] - current[1]
        target = self.mouth_height_open if height <= self.mouth_height_closed + 1 else self.mouth_height_closed
        self._set_mouth_height(target)
        self.root.after(int(1000 / MOUTH_ANIM_RATE_HZ), self._animate_mouth)

    def _set_mouth_height(self, new_height: int):
        x1, y1, x2, _ = self.canvas.coords(self.mouth_rect)
        self.canvas.coords(self.mouth_rect, x1, y1, x2, y1 + new_height)

    # ------------------------------ Transcript & Flow ------------------------------
    def _append_transcript(self, speaker: str, text: str):
        self.transcript.insert(tk.END, f"{speaker}: {text}")
        self.transcript.see(tk.END)
        if self.ws_bridge and speaker in ("Astronaut","Companion"):
            self.ws_bridge.enqueue({"type":"transcript","role":speaker.lower(),"text":text})

    def on_listen_clicked(self):
        if self.listening:
            return
        self.listening = True
        self._append_transcript("System", "Listening… speak now.")
        threading.Thread(target=self._listen_and_respond, daemon=True).start()

    def _listen_and_respond(self):
        text = ""
        try:
            text = self.stt_listen()
        except Exception as e:
            self._append_transcript("System", f"(Speech error) {e}. You can type below and press Respond.")
        finally:
            self.listening = False

        if text:
            self._append_transcript("Astronaut", text)
            reply = self.generate_reply(text)
            self._append_transcript("Companion", reply)
            self.say(reply)
            lbl, score = self._last_sentiment(text)
            mp = MoodPoint(datetime.utcnow().isoformat(), text, lbl, score, self.child_mode.get(), self.last_face_emotion, self.mission_event.get())
            self._log_point(mp)
            self.alert_mgr.update(mp)
            if self.alert_mgr.should_alert():
                self._handle_alert(self.alert_mgr.current_alert())

    def on_text_respond(self):
        text = self.input_var.get().strip()
        if not text:
            return
        self.input_var.set("")
        self._append_transcript("Astronaut", text)
        reply = self.generate_reply(text)
        self._append_transcript("Companion", reply)
        self.say(reply)
        lbl, score = self._last_sentiment(text)
        mp = MoodPoint(datetime.utcnow().isoformat(), text, lbl, score, self.child_mode.get(), self.last_face_emotion, self.mission_event.get())
        self._log_point(mp)
        self.alert_mgr.update(mp)
        if self.alert_mgr.should_alert():
            self._handle_alert(self.alert_mgr.current_alert())

    def _last_sentiment(self, text: str):
        try:
            res = self.sentiment(text)[0]
            return res['label'].upper(), float(res['score'])
        except Exception:
            return "NEUTRAL", 0.5

    def _handle_alert(self, alert):
        try:
            with open(ALERT_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(alert) + "")
        except Exception:
            pass
        self._append_transcript("ALERT", f"{alert['reason']} (severity {alert['severity']})")
        try:
            messagebox.showwarning("Wellness Alert", f"{alert['reason']} Suggested action: {alert['suggestion']}")
        except Exception:
            pass
        if self.ws_bridge:
            self.ws_bridge.enqueue({"type":"alert","data":alert})

# ------------------------------ Alerts ------------------------------
class AlertManager:
    """Raise alerts on clusters of negative signals."""
    def __init__(self):
        self.window = deque(maxlen=20)  # last ~20 interactions
        self.last_alert = None

    def update(self, mp: MoodPoint):
        ts = datetime.fromisoformat(mp.ts.replace('Z',''))
        negative = (mp.label.upper() == "NEGATIVE")
        self.window.append((ts, negative, mp.score, mp.face_emotion))

    def should_alert(self) -> bool:
        if not self.window:
            return False
        now = self.window[-1][0]
        recent = [x for x in self.window if (now - x[0]) <= timedelta(minutes=5)]
        if sum(1 for x in recent if x[1]) >= 3:
            self.last_alert = {"reason":"Cluster of negative signals in 5 min","severity":2, "suggestion":"Initiate brief check‑in; guided breathing; notify support channel."}
            return True
        window15 = [x for x in self.window if (now - x[0]) <= timedelta(minutes=15)]
        if len(window15) >= 5:
            neg_rate = sum(1 for x in window15 if x[1]) / len(window15)
            if neg_rate >= 0.6:
                self.last_alert = {"reason":"Sustained negative mood (≥60% in 15 min)","severity":3, "suggestion":"Scale back workload, schedule rest; escalate if persists."}
                return True
        return False

    def current_alert(self):
        return self.last_alert or {"reason":"","severity":0,"suggestion":""}

# ------------------------------ WS Bridge ------------------------------
class WSBridge:
    def __init__(self):
        self.clients = set()
        self.queue: "queue.Queue[dict]" = queue.Queue()
        self.thread = None
        self.loop = None

    def start(self):
        if websockets is None:
            return
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def enqueue(self, obj: dict):
        try:
            self.queue.put_nowait(obj)
        except Exception:
            pass

    async def _handler(self, websocket):
        self.clients.add(websocket)
        try:
            await websocket.send(json.dumps({"type":"hello","msg":"Astronaut Companion online"}))
            while True:
                # keep connection alive; we broadcast from a separate loop
                try:
                    await asyncio.wait_for(websocket.recv(), timeout=0.2)
                except asyncio.TimeoutError:
                    pass
                await asyncio.sleep(0.02)
        except Exception:
            pass
        finally:
            try:
                self.clients.remove(websocket)
            except KeyError:
                pass

    async def _broadcast_loop(self):
        while True:
            msg = await asyncio.get_event_loop().run_in_executor(None, self.queue.get)
            data = json.dumps(msg)
            dead = []
            for ws in list(self.clients):
                try:
                    await ws.send(data)
                except Exception:
                    dead.append(ws)
            for d in dead:
                try:
                    self.clients.remove(d)
                except Exception:
                    pass

    async def _serve(self):
        async with websockets.serve(self._handler, WS_HOST, WS_PORT):
            await self._broadcast_loop()

    def _run_loop(self):
        try:
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self._serve())
        except Exception:
            pass


if __name__ == "__main__":
    root = tk.Tk()
    app = CompanionApp(root)
    root.mainloop()