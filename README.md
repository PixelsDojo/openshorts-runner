# OpenShorts clip runner

GitHub Actions pipeline Max uses to turn campaign source videos into TikTok / Reels / Shorts clips, with caption packs.

## Trigger

Workflow: `.github/workflows/clip.yml` (`workflow_dispatch`).

Existing inputs still work: `video_url`, `num_clips`, `note`, `source_tag`, `style`, `layout`.

### New optional inputs

| Input | Purpose |
| --- | --- |
| `min_length` | Campaign minimum clip length in seconds (Boxabl example: `12`) |
| `max_length` | Campaign maximum clip length in seconds (Boxabl example: `20`) |
| `exclude_timestamps` | Moments already used, `start-end` seconds, e.g. `12-18,40-55` |
| `start_time` | Slice start for a long livestream (`90` or `0:01:30`) |
| `end_time` | Slice end for a long livestream |
| `campaign_rules` | Free text, e.g. `product in the first 4 seconds; no split-screen` |
| `drive_folder_id` | Upload finished clips and caption packs to this Drive folder |
| `short_source_mode` | `auto` (default), `on`, or `off`. Auto keeps sources under 45s as one clip |

`video_url` may be a YouTube link, a Google Drive **file** link, or a direct mp4/mov URL.

## What changed

1. Sources under 45 seconds are no longer rejected. Short-source mode reframes to 9:16, trims leading/trailing pauses, and burns captions.
2. Google Drive files download through the Drive API with retry/backoff on HTTP 429. yt-dlp is no longer used for Drive.
3. `start_time` / `end_time` cut a slice before clipping, so a 2 GB livestream does not have to be processed whole.
4. Campaign length and exclude windows are enforced. Campaign rules are passed into clip selection.
5. A prebuilt image (`ghcr.io/pixelsdojo/openshorts-runner-clip`) holds Python, ffmpeg, and the Whisper base model. Until that image is published, the workflow falls back to installing tools on the runner.
6. Failures write `artifacts/failure.json` and print a `MAX_FAILURE:` line Max can relay. Secrets are never printed.

## Secrets the owner still needs to add

Already used: `NVIDIA_API_KEY`, `GROQ_API_KEY`.

New, for reliable Drive and YouTube:

| Secret | Why |
| --- | --- |
| `GOOGLE_DRIVE_SERVICE_ACCOUNT` | Full JSON key of a Google service account. Share campaign files and the output folder with that account. This is the reliable Drive path. |
| `GOOGLE_DRIVE_API_KEY` | Optional. Lets anyone-with-the-link Drive files download through the Drive API without a service account. |
| `GOOGLE_DRIVE_ACCESS_TOKEN` | Optional short-lived token. Prefer the service account. |
| `YOUTUBE_COOKIES` | Optional Netscape cookies. Helps YouTube, but cloud IPs are still often blocked. If YouTube fails, upload the file to Drive and rerun with the Drive link. |

YouTube from GitHub Actions is not reliable. The supported fallback is: download on the phone, upload to Drive, pass the Drive file link.

## Outputs

The `clips` artifact contains `clipN.mp4`, `clips.json`, `captions.json`, `pack.md`, and on failure `failure.json`.

If `drive_folder_id` is set and Drive credentials work, the same files are uploaded to that folder.

## Local tests

```bash
pip install pytest
pytest tests/ -v
```
