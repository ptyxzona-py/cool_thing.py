#!/usr/bin/env python3
"""
SBAESCYBERXSYSTEMALGROV2_full.py

Complete script: moviepy-free implementation that:
 - Generates pixel-beep videos (OpenCV)
 - Generates audio (WAV) matching the original beep logic
 - Overlays a randomized title at start, prefixed with Orthodox cross (☦)
 - Muxes audio+video with ffmpeg into an MP4
 - Uploads to YouTube using google-api-python-client, with credential caching and
   fallbacks for oauth flows (run_console if available, otherwise run_local_server)
 - Uses MediaFileUpload for uploads

Requirements:
 - Python 3.7+
 - numpy
 - opencv-python (cv2)
 - ffmpeg (system binary on PATH)
 - google-auth-oauthlib, google-api-python-client
 - (optional) google-auth library included in the above packages

Notes:
 - Ensure client_secrets.json is present (OAuth 2.0 client credentials).
 - First run may open a browser for auth (run_local_server). Credentials are cached to token.json.
"""

import os
import sys
import time
import datetime
import random
import tempfile
import subprocess
import wave
from shutil import which

import numpy as np

try:
    import cv2
except Exception as e:
    print("OpenCV (cv2) is required. Install with: pip install opencv-python", file=sys.stderr)
    raise

# Google API imports
import google_auth_oauthlib.flow
import googleapiclient.discovery
import googleapiclient.errors
from googleapiclient.http import MediaFileUpload
from google.oauth2.credentials import Credentials

# Visual/audio constants
BLOCKS = [
    "▀", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█", "▉", "▊", "▋", "▌", "▍", "▎",
    "▏", "▐", "░", "▒", "▔", "▕", "▙", "▚", "▛", "▜", "▟"
]
ORTHODOX_CROSS = "☦"

DURATION = 16
PIXEL_INTERVAL = 0.5
FLASH_DURATION = 4
FLASH_INTERVAL = 0.2
N_PIXELS = 341
VIDEO_SIZE = (1280, 720)  # (width, height)
FPS = 24
AUDIO_FPS = 48000  # sample rate
TITLE_DISPLAY_SECONDS = 3.0  # seconds to display title overlay at start


def random_title(n_blocks=6):
    blocks = [random.choice(BLOCKS) for _ in range(n_blocks)]
    return ORTHODOX_CROSS + ''.join(blocks)


def random_color():
    return tuple(random.randint(0, 255) for _ in range(3))


def pixel_positions(n, size):
    positions = set()
    w, h = size
    while len(positions) < n:
        positions.add((random.randint(0, w - 1), random.randint(0, h - 1)))
    return list(positions)


def make_frame_factory(pixels, pixel_colors, bg_color, title_text=None):
    w, h = VIDEO_SIZE

    # Text rendering parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    base_font_scale = max(0.6, w / 800 * 1.0)
    font_thickness = max(1, int(w / 500))
    text_color = (255, 255, 255)  # white
    outline_color = (0, 0, 0)  # black

    def make_frame(t):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = bg_color
        if t < DURATION:
            idx = int(t // PIXEL_INTERVAL)
            for i in range(min(idx + 1, N_PIXELS)):
                x, y = pixels[i]
                if 0 <= x < w and 0 <= y < h:
                    img[y, x] = pixel_colors[i]
        else:
            if (int(((t - DURATION) / FLASH_INTERVAL)) % 2) == 0:
                img[:, :] = random_color()

        # Overlay title at the top for TITLE_DISPLAY_SECONDS
        if title_text and t < TITLE_DISPLAY_SECONDS:
            text = title_text
            font_scale = base_font_scale
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            max_w = int(w * 0.95)
            while text_w > max_w and font_scale > 0.2:
                font_scale -= 0.05
                (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            x = int((w - text_w) / 2)
            y = int(text_h + 20)
            # outline
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    cv2.putText(img, text, (x + dx * font_thickness, y + dy * font_thickness),
                                font, font_scale, outline_color, font_thickness * 2, lineType=cv2.LINE_AA)
            cv2.putText(img, text, (x, y), font, font_scale, text_color, font_thickness, lineType=cv2.LINE_AA)
        return img

    return make_frame


def make_audio(duration, pixels, pixel_colors, bg_color):
    sr = AUDIO_FPS
    total_samples = int(sr * duration)
    audio = np.zeros(total_samples, dtype=np.float32)

    t = 0.0
    while t < duration:
        if t < DURATION:
            idx = int(t // PIXEL_INTERVAL)
            if idx < N_PIXELS:
                if (t % PIXEL_INTERVAL) < 0.5:
                    freq = random.randint(1400, 3189)
                    samples = int(sr * 0.5)
                    start = int(t * sr)
                    end = min(start + samples, total_samples)
                    if end > start:
                        times = np.linspace(0, (end - start) / sr, end - start, endpoint=False)
                        beep = 0.2 * np.sin(2 * np.pi * freq * times)
                        audio[start:end] += beep
            t += PIXEL_INTERVAL
        else:
            if ((t - DURATION) % FLASH_INTERVAL) < 0.2:
                freq = random.randint(1400, 3189)
                samples = int(sr * 0.2)
                start = int(t * sr)
                end = min(start + samples, total_samples)
                if end > start:
                    times = np.linspace(0, (end - start) / sr, end - start, endpoint=False)
                    beep = 0.2 * np.sin(2 * np.pi * freq * times)
                    audio[start:end] += beep
            t += FLASH_INTERVAL

    max_val = np.max(np.abs(audio)) if audio.size else 0
    if max_val > 0:
        audio = audio / max(1.0, max_val) * 0.9

    audio_int16 = np.int16(audio * 32767)
    stereo = np.column_stack((audio_int16, audio_int16))
    return stereo, sr


def write_wav(filename, stereo_int16, sr):
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo_int16.tobytes())


def combine_audio_video(video_path, audio_path, output_path):
    if which("ffmpeg") is None:
        print("ffmpeg not found in PATH. Install ffmpeg and ensure it's on PATH.", file=sys.stderr)
        raise RuntimeError("ffmpeg not available")
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_path
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def generate_video(filename, duration, title_text=None):
    pixels = pixel_positions(N_PIXELS, VIDEO_SIZE)
    pixel_colors = [random_color() for _ in range(N_PIXELS)]
    bg_color = random_color()

    make_frame = make_frame_factory(pixels, pixel_colors, bg_color, title_text=title_text)

    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_video_name = tmp_video.name
    tmp_video.close()
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav_name = tmp_wav.name
    tmp_wav.close()

    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_video_name, fourcc, FPS, VIDEO_SIZE)
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter failed to open. Check codec availability on your platform.")
        total_frames = int(np.ceil(duration * FPS))
        for i in range(total_frames):
            t = i / FPS
            frame_rgb = make_frame(t)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
        writer.release()

        stereo_int16, sr = make_audio(duration, pixels, pixel_colors, bg_color)
        write_wav(tmp_wav_name, stereo_int16, sr)

        combine_audio_video(tmp_video_name, tmp_wav_name, filename)
    finally:
        for path in (tmp_video_name, tmp_wav_name):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass


def upload_to_youtube(video_file, title, description, youtube=None, credentials=None):
    """
    Upload using OAuth2. Caches credentials to token.json to avoid repeated interactive auth.
    Tries to use run_console() if available, otherwise run_local_server().
    """
    scopes = ["https://www.googleapis.com/auth/youtube.upload"]
    api_service_name = "youtube"
    api_version = "v3"
    client_secrets_file = "client_secrets.json"
    token_file = "token.json"

    # Try to reuse cached credentials
    if credentials is None and os.path.exists(token_file):
        try:
            credentials = Credentials.from_authorized_user_file(token_file, scopes)
        except Exception:
            # If loading fails, remove token and continue to interactive flow
            try:
                os.remove(token_file)
            except Exception:
                pass
            credentials = None

    if youtube is None or credentials is None:
        flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
            client_secrets_file, scopes)

        # Prefer run_console if present (some older installs), else run_local_server
        if hasattr(flow, "run_console"):
            credentials = flow.run_console()
        else:
            try:
                credentials = flow.run_local_server(port=0)
            except Exception as e:
                print("Interactive browser auth failed or not available on this host.", file=sys.stderr)
                print("Error from run_local_server():", e, file=sys.stderr)
                print("Options:", file=sys.stderr)
                print("  1) Run this script locally where a browser is available.", file=sys.stderr)
                print("  2) Create credentials manually via Google Cloud Console and place token.json.", file=sys.stderr)
                raise

        # Save credentials to token_file if possible
        try:
            creds_json = credentials.to_json()
            with open(token_file, "w") as f:
                f.write(creds_json)
        except Exception:
            # fallback: try pickling (less recommended)
            try:
                import pickle
                with open(token_file + ".pickle", "wb") as pf:
                    pickle.dump(credentials, pf)
            except Exception:
                pass

        youtube = googleapiclient.discovery.build(
            api_service_name, api_version, credentials=credentials)

    body = dict(
        snippet=dict(
            title=title,
            description=description,
            tags=[],
            categoryId='22'
        ),
        status=dict(
            privacyStatus="public"
        )
    )

    media = MediaFileUpload(video_file, chunksize=-1, resumable=True)
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media
    )

    # Perform resumable upload and show basic progress messages
    try:
        response = None
        progress = request
        # googleapiclient returns an HttpRequest; use execute() for small files
        # For larger files the resumable flow can be handled with MediaFileUpload/MediaIoBaseUpload.
        response = request.execute()
    except Exception as e:
        # If resumable upload required different handling, fall back to execute()
        print("Upload failed on resumable path; attempting simple execute. Error:", e, file=sys.stderr)
        response = request.execute()

    print(f"Uploaded video ID: {response.get('id')}")
    return youtube, credentials


def main():
    duration = DURATION + FLASH_DURATION
    total_videos = 1440  # 1 per minute for 24h
    seconds_between = 60

    youtube = None
    credentials = None

    for i in range(total_videos):
        start_time = time.time()
        now = datetime.datetime.now().isoformat()
        print(f"\n[{now}] Starting video {i + 1} of {total_videos}")

        title = random_title()
        description = title
        filename = f"pixel_cross_video_{i+1}.mp4"

        try:
            generate_video(filename, duration, title_text=title)
            print(f"[{now}] Generated video: {filename} (title: {title})")
        except Exception as e:
            print(f"Failed generating video: {e}", file=sys.stderr)
            if os.path.exists(filename):
                try:
                    os.remove(filename)
                except Exception:
                    pass
            elapsed = time.time() - start_time
            if elapsed < seconds_between:
                time.sleep(seconds_between - elapsed)
            continue

        try:
            youtube, credentials = upload_to_youtube(filename, title, description, youtube, credentials)
        except Exception as e:
            print("yt_test_upload-partner = sbaes Failed within error:", e)
        finally:
            if os.path.exists(filename):
                try:
                    os.remove(filename)
                except Exception:
                    pass

        elapsed = time.time() - start_time
        if elapsed < seconds_between:
            time.sleep(seconds_between - elapsed)


if __name__ == "__main__":
    main()
