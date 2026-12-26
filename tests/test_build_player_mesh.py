"""Tests for local PBRM generation. The full integration test uses a licensed local file."""

from pathlib import Path
import struct

import numpy as np
import pytest

from scripts import build_player_mesh as player


def test_skin_reduces_fingers_and_face_to_body():
    parents = np.zeros(55, dtype=int)
    parents[[22, 23, 24]] = 15
    parents[25:28] = [20, 25, 26]
    weights = np.zeros((3, 55))
    weights[0, [27, 20, 18]] = [.65, .15, .20]
    weights[1, [22, 23, 24]] = [.1, .4, .5]
    weights[2, :6] = [.1, .21, .22, .24, .1, .13]
    ids, blend = player._skin(weights, parents)
    assert ids.shape == (3, 4)
    assert ids.max() < 22
    assert (blend.sum(axis=1) == 255).all()
    assert list(ids[0, :2]) == [20, 18]
    assert list(blend[0, :2]) == [204, 51]
    assert (ids[1, 0], blend[1, 0]) == (15, 255)
    assert list(ids[2]) == [3, 2, 1, 5]
    with pytest.raises(ValueError, match="Missing skin weights"):
        player._skin(np.zeros_like(weights), parents)


def test_materials_sample_the_correct_kit_panels():
    centers = np.array([
        [0, .75, 0], [0, .6, .05], [0, .25, .09], [0, .25, -.1],
        [.3, .4, 0], [-.3, .4, 0], [.1, -.12, 0], [.1, -.7, 0],
        [.11, -.93, .04], [-.7, .4, 0],
    ])
    charts = player._charts(centers)
    assert list(player.MATERIAL[charts]) == [0, 1, 2, 2, 2, 2, 3, 4, 5, 6]
    pixels = player._kit_uv(centers, charts) * 1024
    boxes = [
        (16, 20, 252, 492), (260, 20, 498, 492), (534, 22, 756, 246),
        (778, 22, 1004, 246), (534, 266, 1004, 492), (22, 534, 494, 756),
        (534, 534, 1004, 756),
    ]
    for (x, y), (x0, y0, x1, y1) in zip(pixels[2:9], boxes):
        assert x0 <= x <= x1 and y0 <= y <= y1


def test_reject_invalid_inputs_without_overwriting(tmp_path):
    model = tmp_path / "model.npz"
    np.savez(model, v_template=np.zeros((4, 3)))
    output = tmp_path / "mesh.bin"
    args = ["--model", str(model), "--output", str(output)]
    with pytest.raises(SystemExit):
        player.main(args)
    assert not output.exists()
    output.write_bytes(b"existing mesh")
    for flags in ([], ["--force"]):
        with pytest.raises(SystemExit):
            player.main(args + flags)
        assert output.read_bytes() == b"existing mesh"
    original = model.read_bytes()
    with pytest.raises(SystemExit):
        player.main(["--model", str(model), "--output", str(model), "--force"])
    assert model.read_bytes() == original


MODEL = Path(__file__).resolve().parents[1] / "assets/smplx/SMPLX_NEUTRAL.npz"


@pytest.mark.skipif(not MODEL.is_file(), reason="Requires a local SMPL-X neutral model")
def test_local_model_roundtrip_and_portrait_compatibility(tmp_path):
    from soccer_recon.appearance.portrait_shader import verify_globes
    from soccer_recon.appearance.uv_atlas_builder import build_anatomical_uv_atlas, load_pbrm_mesh

    path = tmp_path / "new" / "mesh.bin"
    player.main(["--model", str(MODEL), "--output", str(path)])
    data = path.read_bytes()
    assert data == player.build_mesh(MODEL)
    tag, n, f, version = struct.unpack_from("<4sIII", data)
    assert (tag, f, version) == (b"PBRM", 20908, 1)
    assert len(data) == 16 + 44 * n + 6 * f
    mesh = load_pbrm_mesh(path)
    assert set(mesh["mat"]) == set(range(7))
    assert np.isfinite(mesh["pos"]).all()
    assert np.allclose(np.linalg.norm(mesh["nrm"], axis=1), 1.0)
    assert np.all((mesh["uv"] >= 0) & (mesh["uv"] <= 1))
    assert mesh["bidx"].max() < 22 and mesh["tris"].max() < n
    assert (mesh["bw"].sum(axis=1) == 255).all()
    atlas = build_anatomical_uv_atlas(mesh, uv_size=128)
    assert verify_globes(atlas).sum() == player.EYE_END - player.EYE_START
    assert np.array_equal(atlas["vmapping"][atlas["faces_uv"]], mesh["tris"])
