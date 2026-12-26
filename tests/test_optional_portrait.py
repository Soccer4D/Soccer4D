"""Appearance upgrades can produce Blender textures without a portrait pack."""
import json
import sys

import cv2
import numpy as np
import pytest

from soccer_recon.appearance import upgrade_appearance as appearance


@pytest.mark.parametrize("with_portrait", [False, True])
def test_portraits_are_opt_in(tmp_path, monkeypatch, with_portrait):
    web = tmp_path / "web"
    web.mkdir()
    actor = {"id": "p1", "skin": [0.8, 0.6, 0.4], "hair": [0.2, 0.1, 0.1]}
    (web / "players_appearance.json").write_text(json.dumps({"actors": [actor]}))
    (web / "data.json").write_text('{"frames":[]}')
    (web / "motion.json").write_text("{}")
    (web / "smplx_anim.bin").write_bytes(b"original animation")
    atlas = {
        "tex_valid": np.ones((16, 16), dtype=bool),
        "canon_mat_map": np.ones((16, 16), dtype=np.uint8),
        "canon_xyz_map": np.zeros((16, 16, 3), dtype=np.float32),
    }
    monkeypatch.setattr(appearance, "build_upgraded_canonical_meshes",
                        lambda cache_dir: (atlas, b"UVBM", b"PBRM"))
    args = ["upgrade_appearance", "--web-dir", str(web), "--theme", "generic",
            "--cache-dir", str(tmp_path / "cache"), "--no-web-sync", "--no-broadcast-sample"]
    if with_portrait:
        faces = tmp_path / "faces"
        faces.mkdir()
        uv = np.full((1024, 1024, 3), (102, 153, 204), dtype=np.uint8)
        uv[244:264, 780:820] = 20
        assert cv2.imwrite(str(faces / "p1.jpg"), uv)
        args.extend(["--face-lib-dir", str(faces)])
    else:
        monkeypatch.setattr(appearance, "load_real_face_library",
                            lambda path: pytest.fail("unexpected portrait lookup"))
    monkeypatch.setattr(sys, "argv", args)
    appearance.main()

    manifest = json.loads((web / "player_uv_textures.json").read_text())
    assert manifest["textures"] == ["uv_p1.jpg"] and manifest["actor_tex"] == [0]
    assert (web / "smplx_uv_mesh.bin").read_bytes() == b"UVBM"
    assert (web / "smplx_anim.bin").read_bytes() == b"original animation"
    image = cv2.imread(str(web / "uv_p1.jpg"))
    assert image.shape == (1024, 1024, 3)
    if with_portrait:
        assert image[254, 800].max() < 40
    else:
        np.testing.assert_allclose(image[254, 800], [102, 153, 204], atol=4)
        np.testing.assert_allclose(image[80, 800], [25, 25, 51], atol=4)


def test_explicit_empty_portrait_directory_fails(tmp_path):
    with pytest.raises(FileNotFoundError, match="UV face textures"):
        appearance.load_real_face_library(tmp_path)
