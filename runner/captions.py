"""Caption packs Max can paste: TikTok, Reels, and Shorts."""
from __future__ import annotations

import json
import os
import re


def _first_sentence(transcript: dict) -> str:
    for seg in transcript.get("segments") or []:
        text = (seg.get("text") or "").strip()
        if text:
            return text[:180]
    return ""


def _hashtags(rules: str) -> list[str]:
    tags = re.findall(r"#\w+", rules or "")
    # Keep order, drop duplicates.
    seen = set()
    out = []
    for tag in tags:
        key = tag.lower()
        if key not in seen:
            seen.add(key)
            out.append(tag)
    return out[:8]


def build_pack(clips: list[dict], note: str = "", rules: str = "", transcript: dict | None = None) -> dict:
    tags = _hashtags(f"{rules} {note}")
    tag_str = (" " + " ".join(tags)) if tags else ""
    spoken = _first_sentence(transcript or {})
    packed = []
    for i, clip in enumerate(clips, 1):
        title = (clip.get("title") or clip.get("video_title_for_youtube_short")
                 or spoken or f"Clip {i}")
        tiktok = (clip.get("raw") or {}).get("video_description_for_tiktok") or clip.get("tiktok") or title
        reels = (clip.get("raw") or {}).get("video_description_for_instagram") or clip.get("reels") or title
        if tag_str and tag_str.strip() not in tiktok:
            tiktok = (tiktok.rstrip() + tag_str).strip()
        packed.append({
            "file": clip.get("file") or f"clip{i}.mp4",
            "start": clip.get("start"),
            "end": clip.get("end"),
            "tiktok": tiktok,
            "reels": reels,
            "shorts_title": title[:100],
            "shorts_description": (clip.get("raw") or {}).get("video_description_for_tiktok") or title,
        })
    return {"note": note, "campaign_rules": rules, "clips": packed}


def write_packs(artifacts_dir: str, pack: dict) -> None:
    os.makedirs(artifacts_dir, exist_ok=True)
    with open(os.path.join(artifacts_dir, "captions.json"), "w", encoding="utf-8") as fh:
        json.dump(pack, fh, indent=2, ensure_ascii=False)
    lines = ["# Caption pack", ""]
    for i, clip in enumerate(pack.get("clips") or [], 1):
        lines += [
            f"## Clip {i} ({clip.get('file')})",
            "",
            "TikTok:",
            clip.get("tiktok") or "",
            "",
            "Reels:",
            clip.get("reels") or "",
            "",
            "YouTube Shorts title:",
            clip.get("shorts_title") or "",
            "",
        ]
    with open(os.path.join(artifacts_dir, "pack.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")
