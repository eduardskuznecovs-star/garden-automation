import json
import os
import re
import asyncio
import subprocess
import requests
import edge_tts
import torch
import open_clip

from PIL import Image
from pathlib import Path

OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)

API_KEY = os.environ["PIXABAY_API_KEY"]
VOICE = "ru-RU-SvetlanaNeural"

device = "cpu"


def read_file(name):
    path = OUTPUT / name
    return path.read_text(encoding="utf-8").strip()


title = read_file("title.txt")
script = read_file("script.txt")

print("VIDEO TITLE:", title)
print("VOICE SCRIPT:", script)


# Choose an exact visual topic
title_lower = title.lower()
script_lower = script.lower()
topic_text = title_lower + " " + script_lower

if "цвет" in topic_text or "опада" in topic_text:
    search_term = "tomato flowers blossoms close up"
    visual_prompt = (
        "a close up video of small yellow tomato flowers "
        "blossoming on a tomato plant"
    )

elif "треска" in topic_text:
    search_term = "cracked ripe tomatoes close up"
    visual_prompt = (
        "a close up video of ripe red tomatoes "
        "with visible cracks in their skin"
    )

elif "подвяз" in topic_text:
    search_term = "tying tomato plants to stakes"
    visual_prompt = (
        "a video showing tomato plants being tied "
        "to garden stakes with soft ties"
    )

elif "желте" in topic_text:
    search_term = "yellow leaves on tomato plants"
    visual_prompt = (
        "a close up video of tomato plant leaves "
        "turning yellow"
    )

elif "огур" in topic_text:
    search_term = "cucumber plants growing on vine garden"
    visual_prompt = (
        "a video showing green cucumbers growing "
        "on cucumber plants in a vegetable garden"
    )

elif "клубник" in topic_text:
    search_term = "ripe strawberries growing on plants"
    visual_prompt = (
        "a close up video of ripe red strawberries "
        "growing on strawberry plants"
    )

elif "томат" in topic_text or "помид" in topic_text:
    search_term = "tomato plants growing in vegetable garden"
    visual_prompt = (
        "a video showing tomato plants with tomatoes "
        "growing on them"
    )

else:
    raise Exception(
        "Unknown garden topic. Refusing to use unrelated footage."
    )


print("Searching Pixabay for:", search_term)
print("CLIP target:", visual_prompt)


# Load CLIP model
print("Loading CLIP model...")

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device)
model.eval()

text_input = tokenizer([visual_prompt]).to(device)

with torch.no_grad():
    text_features = model.encode_text(text_input)
    text_features /= text_features.norm(
        dim=-1, keepdim=True
    )

print("CLIP model ready!")


# Search Pixabay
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
    raise Exception("No Pixabay videos found for this topic")


# Prepare folders
clip_dir = OUTPUT / "clips"
clip_dir.mkdir(exist_ok=True)

for old in clip_dir.glob("*"):
    if old.is_file():
        old.unlink()


# Get video duration
def get_duration(path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path)
        ],
        capture_output=True,
        text=True,
        check=True
    )

    return float(result.stdout.strip())


# Check actual video frames with CLIP
def check_video_with_clip(video_path, index):

    duration = get_duration(video_path)

    if duration < 1:
        return 0.0

    sample_times = sorted(set([
        max(0.1, duration * 0.2),
        max(0.1, duration * 0.5),
        max(0.1, duration * 0.8)
    ]))

    scores = []

    for second in sample_times:

        frame_path = clip_dir / f"check_{index}_{len(scores)}.jpg"

        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", str(second),
                    "-i", str(video_path),
                    "-frames:v", "1",
                    str(frame_path)
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True
            )

            if not frame_path.exists():
                continue

            image = preprocess(
                Image.open(frame_path).convert("RGB")
            ).unsqueeze(0).to(device)

            with torch.no_grad():
                image_features = model.encode_image(image)
                image_features /= image_features.norm(
                    dim=-1, keepdim=True
                )

                similarity = (
                    image_features @ text_features.T
                )[0][0].item()

            scores.append(similarity)

        finally:
            if frame_path.exists():
                frame_path.unlink()

    if not scores:
        return 0.0

    return sum(scores) / len(scores), scores

# Load previously used Pixabay video IDs
HISTORY_FILE = OUTPUT / "used_pixabay_videos.json"

if HISTORY_FILE.exists():
    used_video_ids = set(
        json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    )
else:
    used_video_ids = set()

seen_video_ids = set(used_video_ids)

print("Previously used Pixabay videos:", len(used_video_ids))
# Download and verify candidate videos
verified_videos = []

print("Checking Pixabay videos with CLIP...")

candidate_count = 0

for video in videos:

    video_id = str(video.get("id", ""))

    if not video_id or video_id in seen_video_ids:
        continue

    seen_video_ids.add(video_id)
    candidate_count += 1

    if candidate_count > 15:
        break

    index = candidate_count

    medium = video.get("videos", {}).get("medium")

    if not medium or not medium.get("url"):
        continue

    tags = video.get("tags", "")
    raw_path = clip_dir / f"candidate_{index}.mp4"

    try:
        print(f"Downloading candidate {index}: {tags}")

        r = requests.get(medium["url"], timeout=60)
        r.raise_for_status()
        raw_path.write_bytes(r.content)

        result = check_video_with_clip(raw_path, index)

        if isinstance(result, tuple):
            score, frame_scores = result
        else:
            score = result
            frame_scores = []

        print(
            f"CLIP average: {score:.3f}; "
            f"frames: {[round(s, 3) for s in frame_scores]}"
        )

        # At least two frames must show the correct subject
        matching_frames = sum(
            score_value >= 0.18
            for score_value in frame_scores
        )

        if score >= 0.20 and matching_frames >= 2:
            print("VIDEO ACCEPTED")
            verified_videos.append(
    (raw_path, medium, tags, video_id)
)
        else:
            print("VIDEO REJECTED")
            raw_path.unlink(missing_ok=True)

    except Exception as e:
        print("Candidate failed:", e)
        raw_path.unlink(missing_ok=True)


if not verified_videos:
    raise Exception(
        "CLIP rejected all videos. "
        "No suitable footage found. "
        "No unrelated video will be used."
    )


print("Videos accepted by CLIP:", len(verified_videos))


# Prefer portrait videos
verified_videos.sort(
    key=lambda item: (
        item[1].get("height", 0) > item[1].get("width", 0)
    ),
    reverse=True
)


# Normalize accepted clips
normalized = []

selected_video_ids = []

for index, (raw_path, clip, tags, video_id) in enumerate(
    verified_videos[:8], 1
):

    clean_path = clip_dir / f"clip_{index}.mp4"

    print("Preparing verified clip:", tags)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw_path),
            "-vf",
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,fps=30",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(clean_path)
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )

    normalized.append(clean_path)
    selected_video_ids.append(video_id)
    raw_path.unlink(missing_ok=True)


# Save used video IDs permanently
used_video_ids.update(selected_video_ids)

HISTORY_FILE.write_text(
    json.dumps(sorted(used_video_ids), indent=2),
    encoding="utf-8"
)

if not normalized:
    raise Exception("No usable verified clips")


# Create voice
audio_path = OUTPUT / "voice.mp3"
subtitle_path = OUTPUT / "captions.srt"
video_path = OUTPUT / "garden_video.mp4"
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


# Check audio duration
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


# Join verified clips
concat_file = clip_dir / "concat.txt"

concat_file.write_text(
    "".join(
        f"file '{clip.resolve().as_posix()}'\n"
        for clip in normalized
    ),
    encoding="utf-8"
)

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
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    check=True
)


video_duration = get_duration(video_path)

print("Voice duration:", duration)
print("Video duration:", video_duration)

if video_duration < duration:
    raise Exception(
        f"Not enough verified footage: {video_duration:.1f}s "
        f"for {duration:.1f}s voice. "
        "More matching clips are needed."
    )


# Create subtitles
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
        f.write(
            f"{timestamp(start)} --> {timestamp(end)}\n"
        )
        f.write(f"{word['text']}\n\n")


# Subtitle styling - unchanged
subtitle_filter = (
    f"subtitles={subtitle_path.resolve().as_posix()}:"
    "force_style='FontName=DejaVu Sans,"
    "FontSize=15,"
    "Bold=1,"
    "Alignment=2,"
    "MarginV=50,"
    "Outline=3'"
)


# Create final Shorts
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


print("CLIP VERIFIED VIDEOS:", len(normalized))
print("SUCCESS: Garden Shorts created at", final_path)
