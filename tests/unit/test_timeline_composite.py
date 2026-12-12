"""Tests for timeline composite pattern."""
from __future__ import annotations

from storyforge.domain.ir import (
    ActIR,
    CameraMotionIR,
    DialogueLineIR,
    EpisodeIR,
    OverlayIR,
    SceneIR,
    ShotIR,
)
from storyforge.domain.timeline import (
    ActNode,
    EpisodeNode,
    LayerNode,
    SceneNode,
    ShotNode,
    build_timeline_from_ir,
)


class TestLayerNode:
    """Tests for LayerNode leaf."""

    def test_duration_sec(self) -> None:
        layer = LayerNode(asset_id="bg1", duration_sec_value=5.0, layer_type="background")
        assert layer.duration_sec() == 5.0

    def test_collect_asset_ids(self) -> None:
        layer = LayerNode(asset_id="bg1", duration_sec_value=5.0, layer_type="background")
        assert layer.collect_asset_ids() == frozenset(["bg1"])

    def test_shot_count(self) -> None:
        layer = LayerNode(asset_id="bg1", duration_sec_value=5.0, layer_type="background")
        assert layer.shot_count() == 0


class TestShotNode:
    """Tests for ShotNode composite."""

    def test_duration_sec_max_of_layers(self) -> None:
        layers = (
            LayerNode(asset_id="bg1", duration_sec_value=3.0, layer_type="background"),
            LayerNode(asset_id="fg1", duration_sec_value=5.0, layer_type="foreground"),
        )
        shot = ShotNode(
            shot_id="s1",
            layers=layers,
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id=None,
        )
        assert shot.duration_sec() == 5.0

    def test_collect_asset_ids_includes_background_and_dialogue_poses(self) -> None:
        dialogue = (
            DialogueLineIR(speaker_id="sp1", text="Hello", pose_id="pose1"),
            DialogueLineIR(speaker_id="sp2", text="Hi", pose_id="pose2"),
        )
        shot = ShotNode(
            shot_id="s1",
            layers=(
                LayerNode(asset_id="bg1", duration_sec_value=5.0, layer_type="background"),
            ),
            dialogue=dialogue,
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id="sfx1",
        )
        ids = shot.collect_asset_ids()
        assert "bg1" in ids
        assert "pose1" in ids
        assert "pose2" in ids
        assert "sfx1" in ids

    def test_shot_count(self) -> None:
        shot = ShotNode(
            shot_id="s1",
            layers=(
                LayerNode(asset_id="bg1", duration_sec_value=5.0, layer_type="background"),
            ),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id=None,
        )
        assert shot.shot_count() == 1

    def test_collect_asset_ids_excludes_overlay_text(self) -> None:
        dialogue = (
            DialogueLineIR(speaker_id="sp1", text="Hello", pose_id="pose1"),
        )
        shot = ShotNode(
            shot_id="s1",
            layers=(
                LayerNode(asset_id="bg1", duration_sec_value=5.0, layer_type="background"),
            ),
            dialogue=dialogue,
            camera=CameraMotionIR(),
            overlays=(
                OverlayIR(overlay_type="thought_cloud", text="This is overlay text"),
            ),
            sfx_id="sfx1",
        )
        ids = shot.collect_asset_ids()
        assert "bg1" in ids
        assert "pose1" in ids
        assert "sfx1" in ids
        assert "This is overlay text" not in ids


class TestSceneNode:
    """Tests for SceneNode composite."""

    def test_duration_sec_sum_of_shots(self) -> None:
        shot1 = ShotNode(
            shot_id="s1",
            layers=(LayerNode(asset_id="bg1", duration_sec_value=3.0, layer_type="background"),),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id=None,
        )
        shot2 = ShotNode(
            shot_id="s2",
            layers=(LayerNode(asset_id="bg2", duration_sec_value=2.0, layer_type="background"),),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id=None,
        )
        scene = SceneNode(
            scene_id="sc1",
            shots=(shot1, shot2),
            bgm_id="bgm1",
        )
        assert scene.duration_sec() == 5.0

    def test_collect_asset_ids_deduplicated(self) -> None:
        shot1 = ShotNode(
            shot_id="s1",
            layers=(LayerNode(asset_id="bg1", duration_sec_value=3.0, layer_type="background"),),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id="sfx1",
        )
        shot2 = ShotNode(
            shot_id="s2",
            layers=(LayerNode(asset_id="bg1", duration_sec_value=2.0, layer_type="background"),),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id="sfx1",
        )
        scene = SceneNode(
            scene_id="sc1",
            shots=(shot1, shot2),
            bgm_id="bgm1",
        )
        ids = scene.collect_asset_ids()
        assert ids == frozenset(["bg1", "sfx1", "bgm1"])

    def test_shot_count(self) -> None:
        shot1 = ShotNode(
            shot_id="s1",
            layers=(LayerNode(asset_id="bg1", duration_sec_value=3.0, layer_type="background"),),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id=None,
        )
        shot2 = ShotNode(
            shot_id="s2",
            layers=(LayerNode(asset_id="bg2", duration_sec_value=2.0, layer_type="background"),),
            dialogue=(),
            camera=CameraMotionIR(),
            overlays=(),
            sfx_id=None,
        )
        scene = SceneNode(
            scene_id="sc1",
            shots=(shot1, shot2),
            bgm_id=None,
        )
        assert scene.shot_count() == 2


class TestActNode:
    """Tests for ActNode composite."""

    def test_duration_sec_sum_of_scenes(self) -> None:
        scene1 = SceneNode(
            scene_id="sc1",
            shots=(
                ShotNode(
                    shot_id="s1",
                    layers=(
                        LayerNode(
                            asset_id="bg1",
                            duration_sec_value=3.0,
                            layer_type="background",
                        ),
                    ),
                    dialogue=(),
                    camera=CameraMotionIR(),
                    overlays=(),
                    sfx_id=None,
                ),
            ),
            bgm_id=None,
        )
        scene2 = SceneNode(
            scene_id="sc2",
            shots=(
                ShotNode(
                    shot_id="s2",
                    layers=(
                        LayerNode(
                            asset_id="bg2",
                            duration_sec_value=2.0,
                            layer_type="background",
                        ),
                    ),
                    dialogue=(),
                    camera=CameraMotionIR(),
                    overlays=(),
                    sfx_id=None,
                ),
            ),
            bgm_id=None,
        )
        act = ActNode(
            act_number=1,
            title="Act 1",
            scenes=(scene1, scene2),
        )
        assert act.duration_sec() == 5.0

    def test_collect_asset_ids_deduplicated(self) -> None:
        scene1 = SceneNode(
            scene_id="sc1",
            shots=(
                        ShotNode(
                            shot_id="s1",
                            layers=(
                                LayerNode(
                                    asset_id="bg1",
                                    duration_sec_value=3.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id="sfx1",
                        ),
            ),
            bgm_id="bgm1",
        )
        scene2 = SceneNode(
            scene_id="sc2",
            shots=(
                        ShotNode(
                            shot_id="s2",
                            layers=(
                            LayerNode(
                                asset_id="bg1",
                                duration_sec_value=2.0,
                                layer_type="background",
                            ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id="sfx1",
                        ),
            ),
            bgm_id="bgm1",
        )
        act = ActNode(
            act_number=1,
            title="Act 1",
            scenes=(scene1, scene2),
        )
        ids = act.collect_asset_ids()
        assert ids == frozenset(["bg1", "sfx1", "bgm1"])

    def test_shot_count(self) -> None:
        scene1 = SceneNode(
            scene_id="sc1",
            shots=(
                ShotNode(
                    shot_id="s1",
                    layers=(
                        LayerNode(
                            asset_id="bg1",
                            duration_sec_value=3.0,
                            layer_type="background",
                        ),
                    ),
                    dialogue=(),
                    camera=CameraMotionIR(),
                    overlays=(),
                    sfx_id=None,
                ),
            ),
            bgm_id=None,
        )
        scene2 = SceneNode(
            scene_id="sc2",
            shots=(
                ShotNode(
                    shot_id="s2",
                    layers=(
                        LayerNode(
                            asset_id="bg2",
                            duration_sec_value=2.0,
                            layer_type="background",
                        ),
                    ),
                    dialogue=(),
                    camera=CameraMotionIR(),
                    overlays=(),
                    sfx_id=None,
                ),
                        ShotNode(
                            shot_id="s1",
                            layers=(
                                LayerNode(
                                    asset_id="bg3",
                                    duration_sec_value=1.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id=None,
                        ),
            ),
            bgm_id=None,
        )
        act = ActNode(
            act_number=1,
            title="Act 1",
            scenes=(scene1, scene2),
        )
        assert act.shot_count() == 3


class TestEpisodeNode:
    """Tests for EpisodeNode root composite."""

    def test_duration_sec_sum_of_acts(self) -> None:
        act1 = ActNode(
            act_number=1,
            title="Act 1",
            scenes=(
                SceneNode(
                    scene_id="sc1",
                    shots=(
                        ShotNode(
                            shot_id="s1",
                            layers=(
                                LayerNode(
                                    asset_id="bg1",
                                    duration_sec_value=3.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id=None,
                        ),
                    ),
                    bgm_id=None,
                ),
            ),
        )
        act2 = ActNode(
            act_number=2,
            title="Act 2",
            scenes=(
                SceneNode(
                    scene_id="sc2",
                    shots=(
                        ShotNode(
                            shot_id="s2",
                            layers=(
                            LayerNode(
                                asset_id="bg2",
                                duration_sec_value=2.0,
                                layer_type="background",
                            ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id=None,
                        ),
                    ),
                    bgm_id=None,
                ),
            ),
        )
        episode = EpisodeNode(
            episode_id="ep1",
            title="Episode 1",
            style_pack_id="pack1",
            fps=24,
            width=1920,
            height=1080,
            acts=(act1, act2),
        )
        assert episode.duration_sec() == 5.0

    def test_collect_asset_ids_deduplicated(self) -> None:
        act1 = ActNode(
            act_number=1,
            title="Act 1",
            scenes=(
                SceneNode(
                    scene_id="sc1",
                    shots=(
                        ShotNode(
                            shot_id="s1",
                            layers=(
                                LayerNode(
                                    asset_id="bg1",
                                    duration_sec_value=3.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id="sfx1",
                        ),
                    ),
                    bgm_id="bgm1",
                ),
            ),
        )
        act2 = ActNode(
            act_number=2,
            title="Act 2",
            scenes=(
                SceneNode(
                    scene_id="sc2",
                    shots=(
                        ShotNode(
                            shot_id="s2",
                            layers=(
                                LayerNode(
                                    asset_id="bg1",
                                    duration_sec_value=2.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id="sfx1",
                        ),
                    ),
                    bgm_id="bgm1",
                ),
            ),
        )
        episode = EpisodeNode(
            episode_id="ep1",
            title="Episode 1",
            style_pack_id="pack1",
            fps=24,
            width=1920,
            height=1080,
            acts=(act1, act2),
        )
        ids = episode.collect_asset_ids()
        assert ids == frozenset(["bg1", "sfx1", "bgm1"])

    def test_shot_count(self) -> None:
        act1 = ActNode(
            act_number=1,
            title="Act 1",
            scenes=(
                SceneNode(
                    scene_id="sc1",
                    shots=(
                        ShotNode(
                            shot_id="s1",
                            layers=(
                                LayerNode(
                                    asset_id="bg3",
                                    duration_sec_value=1.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id=None,
                        ),
                    ),
                    bgm_id=None,
                ),
            ),
        )
        act2 = ActNode(
            act_number=2,
            title="Act 2",
            scenes=(
                SceneNode(
                    scene_id="sc2",
                    shots=(
                        ShotNode(
                            shot_id="s2",
                            layers=(
                            LayerNode(
                                asset_id="bg2",
                                duration_sec_value=2.0,
                                layer_type="background",
                            ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id=None,
                        ),
                        ShotNode(
                            shot_id="s3",
                            layers=(
                                LayerNode(
                                    asset_id="bg2",
                                    duration_sec_value=2.0,
                                    layer_type="background",
                                ),
                            ),
                            dialogue=(),
                            camera=CameraMotionIR(),
                            overlays=(),
                            sfx_id=None,
                        ),
                    ),
                    bgm_id=None,
                ),
            ),
        )
        episode = EpisodeNode(
            episode_id="ep1",
            title="Episode 1",
            style_pack_id="pack1",
            fps=24,
            width=1920,
            height=1080,
            acts=(act1, act2),
        )
        assert episode.shot_count() == 3


class TestBuildTimelineFromIR:
    """Tests for build_timeline_from_ir function."""

    def test_builds_complete_tree(self) -> None:
        episode_ir = EpisodeIR(
            episode_id="ep1",
            title="Test Episode",
            style_pack_id="pack1",
            acts=(
                ActIR(
                    act_number=1,
                    title="Act 1",
                    scenes=(
                        SceneIR(
                            scene_id="sc1",
                            shots=(
                                ShotIR(
                                    shot_id="s1",
                                    duration_sec=5.0,
                                    background_id="bg1",
                                    dialogue=(
                                        DialogueLineIR(
                                            speaker_id="sp1",
                                            text="Hello",
                                            pose_id="pose1",
                                        ),
                                    ),
                                    overlays=(
                                        OverlayIR(overlay_type="thought_cloud", text="Thinking"),
                                    ),
                                    sfx_id="sfx1",
                                ),
                            ),
                            bgm_id="bgm1",
                        ),
                    ),
                ),
            ),
        )

        episode_node = build_timeline_from_ir(episode_ir)

        assert isinstance(episode_node, EpisodeNode)
        assert episode_node.episode_id == "ep1"
        assert episode_node.duration_sec() == 5.0
        assert episode_node.shot_count() == 1
        ids = episode_node.collect_asset_ids()
        assert "bg1" in ids
        assert "pose1" in ids
        assert "sfx1" in ids
        assert "bgm1" in ids

    def test_multiple_acts_scenes_shots(self) -> None:
        episode_ir = EpisodeIR(
            episode_id="ep1",
            title="Test",
            style_pack_id="pack1",
            acts=(
                ActIR(
                    act_number=1,
                    title="Act 1",
                    scenes=(
                        SceneIR(
                            scene_id="sc1",
                            shots=(
                                ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1"),
                                ShotIR(shot_id="s2", duration_sec=1.0, background_id="bg2"),
                            ),
                        ),
                    ),
                ),
                ActIR(
                    act_number=2,
                    title="Act 2",
                    scenes=(
                        SceneIR(
                            scene_id="sc2",
                            shots=(
                                ShotIR(shot_id="s3", duration_sec=1.0, background_id="bg3"),
                            ),
                        ),
                    ),
                ),
            ),
        )

        episode_node = build_timeline_from_ir(episode_ir)

        assert episode_node.duration_sec() == 3.0
        assert episode_node.shot_count() == 3
        ids = episode_node.collect_asset_ids()
        assert "bg1" in ids
        assert "bg2" in ids
        assert "bg3" in ids