# StoryForge 2D User Guide

Version 1.0.0. This guide uses only commands and configuration supported by the current codebase.

## 1. Prerequisites

Choose local Python or Docker.

- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/getting-started/installation/)**.
- **FFmpeg** available as `ffmpeg` on `PATH` for local rendering. Verify with `ffmpeg -version`.
- **Rhubarb Lip-Sync** is optional. If `rhubarb` is not on `PATH`, live mode uses the built-in heuristic lip-sync fallback; offline mode always uses it.
- **Docker with Compose** is an alternative; the supplied image installs FFmpeg.

## 2. Installation

From a StoryForge checkout:

### Windows PowerShell

```powershell
py -3.11 --version
uv sync --extra studio
```

### macOS / Linux

```bash
python3 --version
uv sync --extra studio
```

### Docker

```bash
docker compose up
```

Open http://127.0.0.1:8000. Stop with `Ctrl+C`; `docker compose down` removes the containers. Project data persists in `./.storyforge`.

## 3. Configuration

The offline demo and standard CLI workflow need **no API keys**. Hosted integrations constructed with `create_live_facade()` use environment variables for provider selection and model overrides.

Start from the template:

- Windows PowerShell: `Copy-Item .env.example .env`
- macOS/Linux: `cp .env.example .env`

Load values into your shell before running a live integration, or uncomment `env_file: .env` in `docker-compose.yml`. Never commit `.env`.

| Variable | Value / default |
|---|---|
| `GEMINI_API_KEY` | Gemini LLM, image, and TTS credential |
| `NVIDIA_API_KEY` | Nemotron LLM credential |
| `STORYFORGE_LLM_PROVIDER` | `gemini` (default) or `nemotron` |
| `STORYFORGE_LLM_MODEL` | `gemini-4-hydrogen` |
| `STORYFORGE_IMAGE_MODEL` | `gemini-nano-banana-3` |
| `STORYFORGE_TTS_MODEL` | `gemini-3.8-flash-tts` |

`STORYFORGE_IMAGE_MODEL` is an adapter-level image configuration value; the current live factory consumes the LLM and TTS model overrides directly.

### Public and private style packs

Public packs live in `packs/public/`:

- `pebble-chibi` (default)
- `editorial-pop`
- `notepaper-sketch`

Set `STORYFORGE_STYLE_PATHS` to additional directories containing pack subdirectories. Separate multiple paths with `;` on Windows or `:` on macOS/Linux. An extra pack with the same directory name overrides the public pack during discovery. Keep private packs out of version control; `packs/private/` is reserved for local assets.

## 4. Use StoryForge

### Zero-cost offline test

```bash
uv run storyforge demo --output-dir ./demo_out
```

The result is `demo_out/demo_episode.mp4`. Checkpoints, generated assets, audio, and render caches are stored under `.storyforge/`.

### Step-by-step CLI workflow

Create `story.txt` containing a short story, then run:

```bash
uv run storyforge draft ./story.txt --episode-id ep01
```

Edit the generated script at `.storyforge/ep01_draft.txt`, then approve and compile it:

```bash
uv run storyforge approve --episode-id ep01 --script ./.storyforge/ep01_draft.txt --approver creator
```

Render and inspect the result:

```bash
uv run storyforge render --episode-id ep01 --output ./episode.mp4
uv run storyforge status --episode-id ep01
```

All commands default to `--work-dir .storyforge`. Use the same `--work-dir` and `--episode-id` across steps when overriding either value.

### Local Web Studio

```bash
uv run storyforge studio
```

Open **http://127.0.0.1:8000**:

1. Enter an episode ID and raw story.
2. Select **Draft**.
3. Edit the script in the HITL textarea.
4. Select **Approve & Compile**.
5. Select **Render MP4** and play the result in the video player.

The server binds to `127.0.0.1` by default. Use `--host`, `--port`, or `--work-dir` only when the corresponding local setup requires them.

## 5. Custom Character Packs

`AssetAutoSlicer.build_character_pack()` writes `character_pack.json` and copies pose images into the pack. A manifest looks like this:

```json
{
  "character_id": "generic_sprite",
  "display_name": "Generic Sprite",
  "height_scale": 1.25,
  "poses": {
    "idle": "idle.png",
    "wave": "wave.png"
  },
  "viseme_mouths": {
    "A": "mouth_a.png",
    "X": "mouth_x.png"
  },
  "default_voice_id": "generic-voice",
  "metadata": {}
}
```

- `character_id`, `display_name`, and at least one pose are required.
- `height_scale` must be greater than `0.1` and less than `2.5`.
- Pose filenames must be unique and remain relative to the pack directory.
- `viseme_mouths`, `default_voice_id`, and `metadata` have defaults and may be omitted.
- `AssetAutoSlicer.load_character_pack()` rejects missing files, absolute paths, and paths outside the pack.

## 6. Troubleshooting

### FFmpeg is not found

Run `ffmpeg -version`. Install FFmpeg and ensure its `bin` directory is on `PATH`, then open a new shell. Docker already includes it.

### An API key error appears

Confirm `GEMINI_API_KEY` or `NVIDIA_API_KEY` is exported in the same shell running the live integration. Offline commands do not need hosted credentials.

### GPU encoding is unavailable

StoryForge checks `ffmpeg -encoders` and selects `h264_nvenc` when advertised; otherwise it uses CPU `libx264`. An advertised NVIDIA encoder still requires compatible hardware and drivers. Fix the local FFmpeg/GPU setup if NVENC initialization fails.

### Rhubarb is not installed

No action is required for offline use. Live mode falls back to deterministic heuristic visemes when `rhubarb` is absent.

### A checkpoint or video is missing

Run draft and approval before render, reuse the same episode ID and work directory, then check `status`. The Web Studio writes rendered video to `.storyforge/<episode_id>/episode.mp4` by default.
