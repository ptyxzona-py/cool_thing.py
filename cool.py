#!/usr/bin/env python3
"""
SBAESCYBERXSYSTEMALGROV2_no_moviepy.py

Replaces moviepy usage with OpenCV for video frame writing and the wave module for audio.
Muxing audio+video uses ffmpeg (must be installed and on PATH).

Usage: same behaviour as original script; run the file to generate and upload videos.

Dependencies:
 - numpy
 - opencv-python (cv2)
 - ffmpeg (system binary, on PATH)
 - google-auth-oauthlib, google-api-python-client (unchanged for upload)

Notes:
 - If ffmpeg or cv2 are not available, the script will exit with a helpful message.
 - Temporary files are cleaned up after combining audio and video.
"""

import numpy as np
import random
import os
import time
import datetime
import subprocess
import tempfile
import sys
import wave
import struct
from shutil import which

# Keep Google API imports as in original script
import google_auth_oauthlib.flow
import googleapiclient.discovery
import googleapiclient.errors

try:
    import cv2
except Exception as e:
    print("OpenCV (cv2) is required. Install with: pip install opencv-python", file=sys.stderr)
    raise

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
VIDEO_SIZE = (1280, 720)
FPS = 24
AUDIO_FPS = 48000  # sample rate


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


def make_frame_factory(pixels, pixel_colors, bg_color):
    """
    Returns a function f(t) -> RGB uint8 image of shape (h, w, 3)
    Mirrors behaviour of your original make_frame:
    - for t < DURATION: gradually lights up pixels every PIXEL_INTERVAL
    - for t >= DURATION: flashes random colors in the FLASH_INTERVAL window
    """
    w, h = VIDEO_SIZE
    def make_frame(t):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = bg_color  # fill background (RGB)
        if t < DURATION:
            idx = int(t // PIXEL_INTERVAL)
            # Light up from 0..idx inclusive, but don't exceed N_PIXELS
            for i in range(min(idx + 1, N_PIXELS)):
                x, y = pixels[i]
                # Ensure coordinates are in bounds
                if 0 <= x < w and 0 <= y < h:
                    img[y, x] = pixel_colors[i]
        else:
            # flashing period after DURATION
            if (int(((t - DURATION) / FLASH_INTERVAL)) % 2) == 0:
                img[:, :] = random_color()
        return img
    return make_frame


def make_audio(duration, pixels, pixel_colors, bg_color):
    """
    Generates a stereo int16 numpy array for duration seconds using the same logic
    as your original make_audio (beeps during pixel lighting and flash windows).
    Returns (audio_samples_int16, sample_rate)
    """
    sr = AUDIO_FPS
    total_samples = int(sr * duration)
    audio = np.zeros(total_samples, dtype=np.float32)

    t = 0.0
    # We'll accumulate by stepping in small increments similar to your logic.
    while t < duration:
        if t < DURATION:
            idx = int(t // PIXEL_INTERVAL)
            if idx < N_PIXELS:
                # originally: if (t % PIXEL_INTERVAL) < 0.5 -> beep for 0.5s
                if (t % PIXEL_INTERVAL) < 0.5:
                    freq = random.randint(1400, 3189)
                    samples = int(sr * 0.5)
                    start = int(t * sr)
                    end = min(start + samples, total_samples)
                    if end > start:
                        times = np.linspace(0, (end - start) / sr, end - start, endpoint=False)
                        beep = 0.2 * np.sin(2 * np.pi * freq * times)
                        # Mix (add) into the audio buffer
                        audio[start:end] += beep
            t += PIXEL_INTERVAL
        else:
            # flashing section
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

    # Normalize/clamp to prevent clipping
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max(1.0, max_val) * 0.9  # scale to 90% of full scale

    # convert to int16 stereo
    audio_int16 = np.int16(audio * 32767)
    stereo = np.column_stack((audio_int16, audio_int16))  # shape (samples, 2)
    return stereo, sr


def write_wav(filename, stereo_int16, sr):
    """
    Writes a stereo int16 numpy array to a WAV file using the wave module.
    """
    n_channels = 2
    sampwidth = 2  # bytes
    n_frames = stereo_int16.shape[0]
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(stereo_int16.tobytes())


def combine_audio_video(video_path, audio_path, output_path):
    """
    Uses ffmpeg to mux audio and video. Requires ffmpeg on PATH.
    """
    if which("ffmpeg") is None:
        print("ffmpeg not found in PATH. Install ffmpeg and ensure it's on PATH.", file=sys.stderr)
        raise RuntimeError("ffmpeg not available")

    # -shortest ensures final file length is the shorter of audio/video if mismatch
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


def generate_video(filename, duration):
    """
    Create a temporary video (no audio) with OpenCV, write audio WAV, then mux with ffmpeg.
    The final result is saved to `filename`.
    """
    pixels = pixel_positions(N_PIXELS, VIDEO_SIZE)
    pixel_colors = [random_color() for _ in range(N_PIXELS)]
    bg_color = random_color()

    make_frame = make_frame_factory(pixels, pixel_colors, bg_color)

    # Temporary files
    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_video_name = tmp_video.name
    tmp_video.close()
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav_name = tmp_wav.name
    tmp_wav.close()

    try:
        # Create video (no audio) with OpenCV
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # cross-platform reasonable choice
        writer = cv2.VideoWriter(tmp_video_name, fourcc, FPS, VIDEO_SIZE)
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter failed to open. Check codec availability on your platform.")

        total_frames = int(np.ceil(duration * FPS))
        for i in range(total_frames):
            t = i / FPS
            frame_rgb = make_frame(t)
            # OpenCV expects BGR
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)

        writer.release()

        # Create audio WAV
        stereo_int16, sr = make_audio(duration, pixels, pixel_colors, bg_color)
        write_wav(tmp_wav_name, stereo_int16, sr)

        # Combine using ffmpeg
        combine_audio_video(tmp_video_name, tmp_wav_name, filename)

    finally:
        # Clean up temp files
        for path in (tmp_video_name, tmp_wav_name):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass


def upload_to_youtube(video_file, title, description, youtube=None, credentials=None):
    scopes = ["https://www.googleapis.com/auth/youtube.upload"]
    api_service_name = "youtube"
    api_version = "v3"
    client_secrets_file = "client_secrets.json"

    if youtube is None or credentials is None:
        # Get credentials and create an API client
        flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
            client_secrets_file, scopes)
        credentials = flow.run_console()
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

    # Note: original used media_body=video_file (may require googleapiclient.http.MediaFileUpload)
    # Keep the call the same as original; if needed adapt to MediaFileUpload.
    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=video_file
    )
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
            generate_video(filename, duration)
            print(f"[{now}] Generated video: {filename}")
        except Exception as e:
            print(f"Failed generating video: {e}", file=sys.stderr)
            # If generation fails, continue to next loop or implement retry logic
            if os.path.exists(filename):
                try:
                    os.remove(filename)
                except Exception:
                    pass
            elapsed = time.time() - start_time
            if elapsed < seconds_between:
                time.sleep(seconds_between - elapsed)
            continue

        # Upload
        try:
            youtube, credentials = upload_to_youtube(filename, title, description, youtube, credentials)
        except Exception as e:
            print("yt_test_upload-partner = sbaes Failed within error:", e)
            # Optionally: retry logic or break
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
