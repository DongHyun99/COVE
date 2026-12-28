import numpy as np
import pytest
import torch
from PIL import Image

from cove.predict import find_images, render, restore


def test_restore_returns_original_size_and_unit_normals():
    normals = restore("surface_normal", torch.randn(3, 16, 16), (30, 50))
    assert normals.shape == (3, 30, 50)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=0), 1.0, atol=1e-5)
    assert restore("human_parsing", torch.randn(7, 16, 16), (30, 50)).shape == (30, 50)


def test_segmentation_colours_follow_voc_palette():
    ids = np.array([[0, 1, 15]], dtype=np.uint8)             # background, aeroplane, person
    pascal = np.asarray(render("semantic_segmentation", ids, "PASCAL"))
    assert pascal.tolist() == [[[0, 0, 0], [128, 0, 0], [192, 128, 128]]]
    nyud = np.asarray(render("semantic_segmentation", ids, "NYUD"))
    assert nyud[0, 0].tolist() == [128, 0, 0]                # class 0 is a real class


def test_depth_renders_near_as_bright():
    depth = np.asarray(render("depth_estimation", np.array([[[1.0, 5.0]]], dtype=np.float32), "NYUD"))
    assert depth[0, 0].tolist() == [255] * 3 and depth[0, 1].tolist() == [0] * 3


def test_find_images_filters_and_rejects_name_clashes(tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "a.jpg")
    (tmp_path / "notes.txt").write_text("x")
    assert find_images([str(tmp_path)]) == [tmp_path / "a.jpg"]
    Image.new("RGB", (4, 4)).save(tmp_path / "a.png")
    with pytest.raises(ValueError):
        find_images([str(tmp_path)])
