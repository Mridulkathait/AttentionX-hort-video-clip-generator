import os
import cv2
import math
import uuid
import shutil
import tempfile
import numpy as np
import streamlit as st
import librosa
import whisper

try:
    import mediapipe as mp
except Exception:
    mp = None

from moviepy.editor import VideoFileClip

st.set_page_config(page_title="AttentionX", layout="wide")

KEYWORDS = [
    "success", "mistake", "learn", "truth", "future", "important",
    "secret", "win", "life", "failure", "growth", "mindset",
    "change", "focus", "discipline", "value", "power", "dream"
]

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("base")

@st.cache_resource
def get_face_detector():
    if mp is None:
        return None
    return mp.solutions.face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.5
    )

def extract_audio(video_path, audio_path):
    clip = VideoFileClip(video_path)
    if clip.audio is not None:
        clip.audio.write_audiofile(audio_path, verbose=False, logger=None)
    clip.close()

def transcribe_video(video_path):
    model = load_whisper_model()
    result = model.transcribe(video_path)
    return result["segments"], result["text"]

def keyword_score(text):
    t = text.lower()
    hits = [k for k in KEYWORDS if k in t]
    score = len(hits) * 2.5
    if "!" in text:
        score += 1.0
    if "you " in t or "we " in t or "i " in t:
        score += 0.5
    return score, hits

def energy_score(audio_path, start, end):
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    s = max(0, int(start * sr))
    e = min(len(y), int(end * sr))
    if e <= s:
        return 0.0
    chunk = y[s:e]
    rms = float(np.sqrt(np.mean(np.square(chunk))))
    return rms

def get_face_x(frame, detector):
    if detector is None:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = detector.process(rgb)
    if not res.detections:
        return None
    det = res.detections[0]
    bbox = det.location_data.relative_bounding_box
    h, w = frame.shape[:2]
    x_center = int((bbox.xmin + bbox.width / 2) * w)
    return x_center

def wrap_text(text, max_chars=34):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = (current + " " + word).strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:3]

def draw_caption(frame, text):
    h, w = frame.shape[:2]
    lines = wrap_text(text, 34)
    y = h - 120
    for i, line in enumerate(lines):
        pos = (40, y + i * 40)
        cv2.putText(frame, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(frame, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

def draw_hook(frame, hook_text):
    cv2.putText(frame, hook_text, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(frame, hook_text, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    return frame

def crop_vertical(frame, focus_x=None):
    h, w = frame.shape[:2]
    target_aspect = 9 / 16
    crop_w = int(h * target_aspect)
    if crop_w > w:
        crop_w = w
    if focus_x is None:
        focus_x = w // 2
    x1 = int(focus_x - crop_w / 2)
    x1 = max(0, min(w - crop_w, x1))
    x2 = x1 + crop_w
    cropped = frame[:, x1:x2]
    resized = cv2.resize(cropped, (720, 1280))
    return resized

def generate_hook(text):
    t = text.lower()
    if "success" in t or "win" in t:
        return "🔥 A moment about success"
    if "mistake" in t or "failure" in t:
        return "⚡ A powerful lesson"
    if "future" in t or "dream" in t:
        return "🚀 Think about your future"
    if "truth" in t or "important" in t:
        return "💡 This is the real truth"
    return "🎯 High-impact moment"

def process_segment(video_path, audio_path, seg, out_dir, idx):
    start = float(seg["start"])
    end = float(seg["end"])
    text = seg["text"].strip()

    temp_silent = os.path.join(out_dir, f"silent_{idx}.mp4")
    output_path = os.path.join(out_dir, f"clip_{idx}.mp4")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, int(start * fps))
    end_frame = min(total_frames - 1, int(end * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_silent, fourcc, fps, (720, 1280))

    detector = get_face_detector()
    focus_x = None
    last_detect = -999

    current_frame = start_frame
    while current_frame <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        if (current_frame - start_frame) % 12 == 0:
            fx = get_face_x(frame, detector)
            if fx is not None:
                if focus_x is None:
                    focus_x = fx
                else:
                    focus_x = int(0.7 * focus_x + 0.3 * fx)

        if focus_x is None:
            focus_x = frame.shape[1] // 2

        out = crop_vertical(frame, focus_x)
        out = draw_hook(out, generate_hook(text))
        out = draw_caption(out, text)
        writer.write(out)

        current_frame += 1

    writer.release()
    cap.release()

    original = VideoFileClip(video_path).subclip(start, end)
    silent = VideoFileClip(temp_silent)
    final = silent.set_audio(original.audio)
    final.write_videofile(output_path, codec="libx264", audio_codec="aac", fps=fps, verbose=False, logger=None)
    silent.close()
    original.close()
    final.close()

    return output_path

def rank_segments(video_path, segments):
    temp_audio = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4().hex}.wav")
    extract_audio(video_path, temp_audio)

    scored = []
    energies = []
    for seg in segments:
        start = float(seg["start"])
        end = float(seg["end"])
        text = seg["text"].strip()
        if end - start < 4:
            continue

        kscore, hits = keyword_score(text)
        escore = energy_score(temp_audio, start, end)
        energies.append(escore)
        scored.append({
            "segment": seg,
            "keyword_score": kscore,
            "hits": hits,
            "energy": escore,
        })

    if not scored:
        os.remove(temp_audio)
        return []

    max_energy = max(energies) if energies else 1.0
    for item in scored:
        dur = float(item["segment"]["end"]) - float(item["segment"]["start"])
        duration_bonus = 1.0 if dur >= 8 else 0.3
        energy_norm = (item["energy"] / max_energy) if max_energy > 0 else 0
        final_score = (item["keyword_score"] * 2.2) + (energy_norm * 5.0) + duration_bonus
        item["final_score"] = round(final_score, 2)
        item["reason"] = ", ".join(item["hits"]) if item["hits"] else "strong delivery"

    scored.sort(key=lambda x: x["final_score"], reverse=True)
    os.remove(temp_audio)
    return scored[:3]

def main():
    st.title("AttentionX: AI Viral Clip Engine")
    st.write("Upload a long video and automatically generate short, vertical, captioned clips.")

    uploaded = st.file_uploader("Upload video", type=["mp4", "mov", "mkv", "webm"])

    if uploaded:
        temp_dir = tempfile.mkdtemp()
        video_path = os.path.join(temp_dir, uploaded.name)

        with open(video_path, "wb") as f:
            f.write(uploaded.read())

        if st.button("Generate Viral Clips"):
            with st.spinner("Transcribing and scoring moments..."):
                segments, full_text = transcribe_video(video_path)
                top_segments = rank_segments(video_path, segments)

            if not top_segments:
                st.error("No good segments found.")
                shutil.rmtree(temp_dir)
                return

            st.success("Top clips selected successfully!")

            st.subheader("Transcript Preview")
            st.write(full_text[:1200] + ("..." if len(full_text) > 1200 else ""))

            st.subheader("Selected Moments")
            for i, item in enumerate(top_segments, start=1):
                seg = item["segment"]
                st.markdown(
                    f"**Clip {i}**  \n"
                    f"Score: `{item['final_score']}`  \n"
                    f"Reason: `{item['reason']}`  \n"
                    f"Time: `{round(seg['start'], 2)}s - {round(seg['end'], 2)}s`"
                )

            outputs_dir = os.path.join(temp_dir, "outputs")
            os.makedirs(outputs_dir, exist_ok=True)

            st.subheader("Generated Clips")
            for i, item in enumerate(top_segments, start=1):
                with st.spinner(f"Creating clip {i}..."):
                    out_path = process_segment(video_path, None, item["segment"], outputs_dir, i)

                st.video(out_path)
                with open(out_path, "rb") as f:
                    st.download_button(
                        f"Download Clip {i}",
                        f,
                        file_name=f"attentionx_clip_{i}.mp4",
                        mime="video/mp4"
                    )

            st.info("Your clips are ready. Use the demo video link in README and submit the GitHub repo.")

        st.caption("Tip: use a clean speaking video for best results.")
    else:
        st.write("Upload a video to begin.")

if __name__ == "__main__":
    main()
    