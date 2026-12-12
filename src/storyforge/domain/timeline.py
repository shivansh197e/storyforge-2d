"""Timeline composite pattern - zero infrastructure imports."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from storyforge.domain.ir import (
    AudioMixConfig,
    CameraMotionIR,
    DialogueLineIR,
    EpisodeIR,
    OverlayIR,
)


class TimelineNode(ABC):
    """Abstract base for timeline composite nodes."""

    @abstractmethod
    def duration_sec(self) -> float:
        """Total duration in seconds."""
        ...

    @abstractmethod
    def collect_asset_ids(self) -> frozenset[str]:
        """Collect all unique asset IDs referenced in this subtree."""
        ...

    @abstractmethod
    def shot_count(self) -> int:
        """Total number of shots in this subtree."""
        ...


@dataclass(frozen=True, slots=True)
class LayerNode(TimelineNode):
    """Leaf node - a single layer (audio/video/overlay)."""
    asset_id: str
    duration_sec_value: float
    layer_type: str

    def duration_sec(self) -> float:
        return self.duration_sec_value

    def collect_asset_ids(self) -> frozenset[str]:
        return frozenset([self.asset_id])

    def shot_count(self) -> int:
        return 0


@dataclass(frozen=True, slots=True)
class ShotNode(TimelineNode):
    """Composite node - a shot composed of layers."""
    shot_id: str
    layers: tuple[LayerNode, ...]
    dialogue: tuple[DialogueLineIR, ...]
    camera: CameraMotionIR
    overlays: tuple[OverlayIR, ...]
    sfx_id: str | None

    def duration_sec(self) -> float:
        return max((layer.duration_sec() for layer in self.layers), default=0.0)

    def collect_asset_ids(self) -> frozenset[str]:
        ids: set[str] = set()
        for layer in self.layers:
            ids.update(layer.collect_asset_ids())
        for line in self.dialogue:
            ids.add(line.pose_id)
        if self.sfx_id:
            ids.add(self.sfx_id)
        return frozenset(ids)

    def shot_count(self) -> int:
        return 1


@dataclass(frozen=True, slots=True)
class SceneNode(TimelineNode):
    """Composite node - a scene composed of shots."""
    scene_id: str
    shots: tuple[ShotNode, ...]
    bgm_id: str | None

    def duration_sec(self) -> float:
        return sum(shot.duration_sec() for shot in self.shots)

    def collect_asset_ids(self) -> frozenset[str]:
        ids: set[str] = set()
        for shot in self.shots:
            ids.update(shot.collect_asset_ids())
        if self.bgm_id:
            ids.add(self.bgm_id)
        return frozenset(ids)

    def shot_count(self) -> int:
        return sum(shot.shot_count() for shot in self.shots)


@dataclass(frozen=True, slots=True)
class ActNode(TimelineNode):
    """Composite node - an act composed of scenes."""
    act_number: int
    title: str
    scenes: tuple[SceneNode, ...]

    def duration_sec(self) -> float:
        return sum(scene.duration_sec() for scene in self.scenes)

    def collect_asset_ids(self) -> frozenset[str]:
        ids: set[str] = set()
        for scene in self.scenes:
            ids.update(scene.collect_asset_ids())
        return frozenset(ids)

    def shot_count(self) -> int:
        return sum(scene.shot_count() for scene in self.scenes)


@dataclass(frozen=True, slots=True)
class EpisodeNode(TimelineNode):
    """Root composite node - an episode composed of acts."""
    episode_id: str
    title: str
    style_pack_id: str
    fps: int
    width: int
    height: int
    acts: tuple[ActNode, ...]
    audio_mix: AudioMixConfig = field(default_factory=AudioMixConfig)

    def duration_sec(self) -> float:
        return sum(act.duration_sec() for act in self.acts)

    def collect_asset_ids(self) -> frozenset[str]:
        ids: set[str] = set()
        for act in self.acts:
            ids.update(act.collect_asset_ids())
        return frozenset(ids)

    def shot_count(self) -> int:
        return sum(act.shot_count() for act in self.acts)


def build_timeline_from_ir(episode: EpisodeIR) -> EpisodeNode:
    """Build EpisodeNode composite tree from EpisodeIR."""
    acts: list[ActNode] = []

    for act_ir in episode.acts:
        scenes: list[SceneNode] = []

        for scene_ir in act_ir.scenes:
            shots: list[ShotNode] = []

            for shot_ir in scene_ir.shots:
                layers = (
                    LayerNode(
                        asset_id=shot_ir.background_id,
                        duration_sec_value=shot_ir.duration_sec,
                        layer_type="background",
                    ),
                )

                shot_node = ShotNode(
                    shot_id=shot_ir.shot_id,
                    layers=layers,
                    dialogue=shot_ir.dialogue,
                    camera=shot_ir.camera,
                    overlays=shot_ir.overlays,
                    sfx_id=shot_ir.sfx_id,
                )
                shots.append(shot_node)

            scene_node = SceneNode(
                scene_id=scene_ir.scene_id,
                shots=tuple(shots),
                bgm_id=scene_ir.bgm_id,
            )
            scenes.append(scene_node)

        act_node = ActNode(
            act_number=act_ir.act_number,
            title=act_ir.title,
            scenes=tuple(scenes),
        )
        acts.append(act_node)

    return EpisodeNode(
        episode_id=episode.episode_id,
        title=episode.title,
        style_pack_id=episode.style_pack_id,
        fps=episode.fps,
        width=episode.width,
        height=episode.height,
        acts=tuple(acts),
        audio_mix=episode.audio_mix,
    )