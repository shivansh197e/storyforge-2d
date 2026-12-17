"""CLI workflow tests using Typer's isolated command runner."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from storyforge.application.studio_facade import StudioEngineFacade
from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker
from storyforge.presentation import cli
from storyforge.presentation.factory import create_offline_facade

runner = CliRunner()


class FakeRenderBackend(IRenderBackend):
    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"cli-chunk")
        return RenderChunkResult(
            chunk_path=output_path,
            duration_ms=5000,
            frame_count=60,
            metadata={"scene_id": str(scene_ir["scene_id"])},
        )

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"cli-master")
        return output_path


def test_cli_draft_approve_status_render_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renderer = FakeRenderBackend()

    def offline_with_fake_renderer(
        work_dir: Path,
        **kwargs: object,
    ) -> tuple[StudioEngineFacade, SQLiteCheckpointCaretaker]:
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            fps=12,
            renderer_override=renderer,
        )

    monkeypatch.setattr(cli, "create_offline_facade", offline_with_fake_renderer)
    work_dir = tmp_path / "studio"
    story_file = tmp_path / "story.txt"
    story_file.write_text("A generic character finds a way home.", encoding="utf-8")

    drafted = runner.invoke(
        cli.app,
        ["draft", str(story_file), "--episode-id", "ep-test", "--work-dir", str(work_dir)],
    )
    script_path = work_dir / "ep-test_draft.txt"
    assert drafted.exit_code == 0, drafted.output
    assert "DRAFT" in drafted.output
    assert script_path.is_file()

    approved = runner.invoke(
        cli.app,
        [
            "approve",
            "--episode-id",
            "ep-test",
            "--script",
            str(script_path),
            "--approver",
            "reviewer",
            "--work-dir",
            str(work_dir),
        ],
    )
    assert approved.exit_code == 0, approved.output
    assert "APPROVED" in approved.output
    assert "Compiled shots: 1" in approved.output

    status = runner.invoke(
        cli.app,
        ["status", "--episode-id", "ep-test", "--work-dir", str(work_dir)],
    )
    assert status.exit_code == 0, status.output
    assert "APPROVED" in status.output
    assert "DRAFT" in status.output

    output_path = tmp_path / "output" / "episode.mp4"
    rendered = runner.invoke(
        cli.app,
        [
            "render",
            "--episode-id",
            "ep-test",
            "--output",
            str(output_path),
            "--work-dir",
            str(work_dir),
        ],
    )
    assert rendered.exit_code == 0, rendered.output
    assert "MASTERED" in rendered.output
    assert output_path.read_bytes() == b"cli-master"


def test_cli_missing_episode_status_exits_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def offline_with_fake_renderer(
        work_dir: Path,
        **kwargs: object,
    ) -> tuple[StudioEngineFacade, SQLiteCheckpointCaretaker]:
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            renderer_override=FakeRenderBackend(),
        )

    monkeypatch.setattr(cli, "create_offline_facade", offline_with_fake_renderer)
    result = runner.invoke(
        cli.app,
        ["status", "--episode-id", "missing", "--work-dir", str(tmp_path / "studio")],
    )

    assert result.exit_code == 1
    assert "Episode checkpoint not found: missing" in result.output


def test_cli_live_flag_selects_live_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []

    def live_with_fake_renderer(work_dir: Path):
        calls.append(work_dir)
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            renderer_override=FakeRenderBackend(),
        )

    monkeypatch.setattr(cli, "create_live_facade", live_with_fake_renderer)
    story_file = tmp_path / "story.txt"
    story_file.write_text("A generic story.", encoding="utf-8")
    work_dir = tmp_path / "studio"

    result = runner.invoke(
        cli.app,
        [
            "draft",
            str(story_file),
            "--episode-id",
            "live-episode",
            "--work-dir",
            str(work_dir),
            "--live",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [work_dir]


@pytest.mark.parametrize("episode_id", ["", "../secret", "nested/id", "nested\\secret"])
def test_cli_rejects_unsafe_episode_ids(episode_id: str, tmp_path: Path) -> None:
    result = runner.invoke(
        cli.app,
        [
            "status",
            "--episode-id",
            episode_id,
            "--work-dir",
            str(tmp_path / "studio"),
        ],
    )

    assert result.exit_code == 1
    assert "Unsafe episode_id" in result.output


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_storyforge_demo_smoke(tmp_path: Path) -> None:
    output_dir = tmp_path / "demo"
    result = runner.invoke(
        cli.app,
        [
            "demo",
            "--output-dir",
            str(output_dir),
            "--work-dir",
            str(tmp_path / "studio"),
            "--width",
            "320",
            "--height",
            "180",
            "--fps",
            "12",
        ],
    )

    assert result.exit_code == 0, result.output
    output_path = output_dir / "demo_episode.mp4"
    assert output_path.is_file()
    assert output_path.stat().st_size > 1000
