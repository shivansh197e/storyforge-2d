"""Typer and Rich command-line interface for offline StoryForge workflows."""
# ruff: noqa: B008  # Typer declares options through parameter defaults.
from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from storyforge.domain.errors import StudioPluginError
from storyforge.presentation.factory import create_live_facade, create_offline_facade

app = typer.Typer(
    name="storyforge",
    help="StoryForge 2D — Pure-Python 2D Storytime Animation Engine.",
)
console = Console()


def _print_error(error: StudioPluginError | FileNotFoundError) -> None:
    console.print(f"[bold red]Error:[/bold red] {error}")


def _validate_episode_id(episode_id: str) -> None:
    if not episode_id or any(token in episode_id for token in ("..", "/", "\\")):
        raise StudioPluginError("Unsafe episode_id", provider="cli", retryable=False)


@app.command()
def demo(
    output_dir: Path = typer.Option(Path("demo_out"), "--output-dir"),
    width: int = 640,
    height: int = 360,
    fps: int = 12,
    work_dir: Path = typer.Option(Path(".storyforge"), "--work-dir"),
) -> None:
    """Run the complete offline draft-to-master demo."""
    facade, store = create_offline_facade(
        work_dir,
        width=width,
        height=height,
        fps=fps,
    )
    try:
        draft_result = facade.draft_story(
            episode_id="demo_episode",
            raw_story="A geometric hero follows a paper trail home.",
            target_minutes=1,
        )
        facade.approve_and_compile(
            episode_id="demo_episode",
            approver="creator",
            edited_script=draft_result.formatted_script,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        result = facade.render_episode(
            episode_id="demo_episode",
            output_video_path=output_dir / "demo_episode.mp4",
        )
        table = Table(title="StoryForge Offline Demo")
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Episode ID", result.episode_id)
        table.add_row("Final state", result.state_name)
        table.add_row("Output path", str(result.output_video_path))
        console.print(table)
    except (StudioPluginError, FileNotFoundError) as err:
        _print_error(err)
        raise typer.Exit(code=1) from err
    finally:
        store.close()


@app.command()
def draft(
    story_file: Path,
    episode_id: str = typer.Option("ep01", "--episode-id"),
    target_minutes: int = 15,
    work_dir: Path = typer.Option(Path(".storyforge"), "--work-dir"),
    live: bool = typer.Option(False, "--live", help="Use hosted LLM/TTS providers from .env"),
) -> None:
    """Draft a formatted script from a UTF-8 story file."""
    facade_factory = create_live_facade if live else create_offline_facade
    facade, closer = facade_factory(work_dir)
    try:
        _validate_episode_id(episode_id)
        raw_story = story_file.read_text(encoding="utf-8")
        result = facade.draft_story(
            episode_id=episode_id,
            raw_story=raw_story,
            target_minutes=target_minutes,
        )
        script_path = work_dir / f"{episode_id}_draft.txt"
        script_path.write_text(result.formatted_script, encoding="utf-8")
        console.print(f"[green]{result.state_name}[/green] Script: {script_path}")
    except (StudioPluginError, FileNotFoundError) as err:
        _print_error(err)
        raise typer.Exit(code=1) from err
    finally:
        closer.close()


@app.command()
def approve(
    episode_id: str = typer.Option("ep01", "--episode-id"),
    script_file: Path = typer.Option(..., "--script"),
    approver: str = typer.Option("creator", "--approver"),
    style_pack: str = typer.Option("pebble-chibi", "--style-pack"),
    work_dir: Path = typer.Option(Path(".storyforge"), "--work-dir"),
    live: bool = typer.Option(False, "--live", help="Use hosted LLM/TTS providers from .env"),
) -> None:
    """Approve an edited script and compile its episode IR."""
    facade_factory = create_live_facade if live else create_offline_facade
    facade, closer = facade_factory(work_dir)
    try:
        _validate_episode_id(episode_id)
        edited_script = script_file.read_text(encoding="utf-8")
        result = facade.approve_and_compile(
            episode_id=episode_id,
            approver=approver,
            edited_script=edited_script,
            style_pack_id=style_pack,
        )
        shot_count = sum(
            len(scene.shots)
            for act in result.episode_ir.acts
            for scene in act.scenes
        )
        console.print(f"[green]APPROVED[/green] Compiled shots: {shot_count}")
    except (StudioPluginError, FileNotFoundError) as err:
        _print_error(err)
        raise typer.Exit(code=1) from err
    finally:
        closer.close()


@app.command()
def render(
    episode_id: str = typer.Option("ep01", "--episode-id"),
    output: Path = typer.Option(Path("episode.mp4"), "--output"),
    work_dir: Path = typer.Option(Path(".storyforge"), "--work-dir"),
    live: bool = typer.Option(False, "--live", help="Use hosted LLM/TTS providers from .env"),
) -> None:
    """Render and master a compiled episode."""
    facade_factory = create_live_facade if live else create_offline_facade
    facade, closer = facade_factory(work_dir)
    try:
        _validate_episode_id(episode_id)
        result = facade.render_episode(
            episode_id=episode_id,
            output_video_path=output,
        )
        console.print(f"[green]{result.state_name}[/green] Video: {result.output_video_path}")
    except (StudioPluginError, FileNotFoundError) as err:
        _print_error(err)
        raise typer.Exit(code=1) from err
    finally:
        closer.close()


@app.command()
def status(
    episode_id: str = typer.Option("ep01", "--episode-id"),
    work_dir: Path = typer.Option(Path(".storyforge"), "--work-dir"),
    live: bool = typer.Option(False, "--live", help="Use hosted LLM/TTS providers from .env"),
) -> None:
    """Print episode state and lifecycle transition history."""
    facade_factory = create_live_facade if live else create_offline_facade
    facade, closer = facade_factory(work_dir)
    try:
        _validate_episode_id(episode_id)
        status_data = facade.get_status(episode_id)
        console.print(f"State: [green]{status_data['state']}[/green]")
        console.print(f"History: {status_data['history']}")
    except (StudioPluginError, FileNotFoundError) as err:
        _print_error(err)
        raise typer.Exit(code=1) from err
    finally:
        closer.close()


@app.command()
def studio(
    host: str = "127.0.0.1",
    port: int = 8000,
    work_dir: Path = typer.Option(Path(".storyforge"), "--work-dir"),
    live: bool = typer.Option(False, "--live", help="Use hosted LLM/TTS providers from .env"),
) -> None:
    """Launch the local FastAPI web studio."""
    import uvicorn

    from storyforge.presentation.web_studio import create_studio_app

    facade_factory = create_live_facade if live else create_offline_facade
    mode = "LIVE" if live else "OFFLINE"
    app = create_studio_app(work_dir=work_dir, facade_factory=facade_factory, mode=mode)
    uvicorn.run(app, host=host, port=port)
