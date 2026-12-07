
import os
import re
import asyncio
import subprocess
import requests
import edge_tts
from pathlib import Path

OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)

API_KEY = os.environ["PIXABAY_API_KEY"]
VOICE = "ru-RU-SvetlanaNeural"

def read_file(name):
    path = OUTPUT / name
    return path.read_text(encoding="utf-8").strip()

title = read_file("title.txt")
script = read_file("script.txt")
print("VIDEO TITLE:", title)
print("VOICE SCRIPT:", script)


# Extract the main topic from the title
title_lower = title.lower()

if "подвяз" in title_lower:
    search_term = "tying tomato plants to stakes"
elif "желте" in title_lower:
    search_term = "yellow tomato leaves plant"
elif "цвет" in title_lower or "опада" in title_lower:
    search_term = "tomato flowers blossom close up"
elif "треска" in title_lower:
    search_term = "cracked ripe tomatoes"
elif "ошиб" in title_lower:
    search_term = "tomato gardening mistakes plant care"
elif "огур" in title_lower:
    if "горьк" in title_lower:
        search_term = "fresh cucumbers growing on vine"
    else:
        search_term = "cucumber plants vegetable garden"
elif "клубник" in title_lower:
    search_term = "ripe strawberries growing on plants"
else:
    search_term = "vegetable gardening different plants"

print("Searching Pixabay for:", search_term)

response = requests.get(
    "https://pixabay.com/api/videos/",
    params={
        "key": API_KEY,
        "q": search_term,
        "per_page": 50,
        "safesearch": "true"
    },
    timeout=30
)

response.raise_for_status()

videos = response.json().get("hits", [])

if not videos:
    raise Exception("No garden videos found")

clips = []

for video in videos:
    medium = video.get("videos", {}).get("medium")
    if medium and medium.get("url"):
        clips.append(medium)

clips.sort(
    key=lambda clip: clip.get("height", 0) > clip.get("width", 0),
    reverse=True
)

clip_dir = OUTPUT / "clips"
clip_dir.mkdir(exist_ok=True)

for old in clip_dir.glob("*.mp4"):
    old.unlink()

normalized = []

for index, clip in enumerate(clips[:8], 1):
    raw = clip_dir / f"raw_{index}.mp4"
    clean = clip_dir / f"clip_{index}.mp4"

    print("Downloading garden clip:", index)

    r = requests.get(clip["url"], timeout=60)
    r.raise_for_status()
    raw.write_bytes(r.content)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw),
            "-vf",
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,fps=30",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(clean)
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )

    normalized.append(clean)

if not normalized:
    raise Exception("No usable garden clips")

concat_file = clip_dir / "concat.txt"
concat_file.write_text(
    "".join(f"file '{clip.resolve().as_posix()}'\n" for clip in normalized),
    encoding="utf-8"
)

video_path = OUTPUT / "garden_video.mp4"

subprocess.run(
    [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_file),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-r", "30",
        str(video_path)
    ],
    check=True
)

audio_path = OUTPUT / "voice.mp3"
subtitle_path = OUTPUT / "captions.srt"
final_path = OUTPUT / "Shorts.mp4"


async def create_voice():
    for attempt in range(1, 4):
        try:
            communicate = edge_tts.Communicate(
                script,
                voice=VOICE,
                rate="+5%",
                boundary="WordBoundary"
            )

            boundaries = []

            with open(audio_path, "wb") as audio_file:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_file.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        boundaries.append({
                            "text": chunk["text"],
                            "start": chunk["offset"] / 10000000
                        })

            if boundaries and audio_path.stat().st_size > 0:
                return boundaries

            raise Exception("No audio or voice boundaries received")

        except Exception as e:
            print(f"Voice attempt {attempt}/3 failed: {e}")

            if attempt == 3:
                raise

            await asyncio.sleep(10)


boundaries = asyncio.run(create_voice())

if not boundaries:
    raise Exception("No voice boundaries received")

result = subprocess.run(
    [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path)
    ],
    capture_output=True,
    text=True,
    check=True
)

duration = float(result.stdout.strip())

def timestamp(seconds):
    ms = round(seconds * 1000)
    hours = ms // 3600000
    minutes = (ms % 3600000) // 60000
    seconds_part = (ms % 60000) // 1000
    milliseconds = ms % 1000
    return (
        f"{hours:02}:{minutes:02}:"
        f"{seconds_part:02},{milliseconds:03}"
    )

with subtitle_path.open("w", encoding="utf-8") as f:
    for index, word in enumerate(boundaries):
        start = word["start"]
        end = (
            boundaries[index + 1]["start"]
            if index + 1 < len(boundaries)
            else duration
        )

        f.write(f"{index + 1}\n")
        f.write(f"{timestamp(start)} --> {timestamp(end)}\n")
        f.write(f"{word['text']}\n\n")

subtitle_filter = (
    f"subtitles={subtitle_path.resolve().as_posix()}:"
    "force_style='FontName=DejaVu Sans,"
    "FontSize=15,"
    "Bold=1,"
    "Alignment=2,"
    "MarginV=50,"
    "Outline=3'"
)

subprocess.run(
    [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-vf",
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920," + subtitle_filter,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        str(final_path)
    ],
    check=True
)

print("SUCCESS: Garden Shorts created at", final_path)
