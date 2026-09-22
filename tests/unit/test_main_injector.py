"""Smoke test cho main_injector: chạy ra ảnh + JSON, và 2 lần cùng seed cùng checksum."""

import hashlib
import random

from PIL import Image

from src.injector import main_injector as mi

IMAGE_SHAPE = (375, 1242)


def _cfg(tmp_path):
    return {
        "dataset": {"image_shape": list(IMAGE_SHAPE), "clean_split_dir": str(tmp_path / "no_split"), "split": "train"},
        "injector_settings": {
            "global_seed": 42,
            "noise_levels": {"light": 5, "medium": 15, "heavy": 30},
            "class_confusion": {"Car": ["Van"]},
        },
        "model_versions": {"injector": "test"},
    }


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_real_config_has_required_keys():
    cfg = mi.load_config()
    assert cfg["injector_settings"]["global_seed"] == 42
    assert set(cfg["injector_settings"]["noise_levels"]) == {"light", "medium", "heavy"}


def test_make_demo_frame_boxes_inside_image():
    frame_id, img, boxes = mi.make_demo_frame("f0", IMAGE_SHAPE, random.Random(0))
    assert frame_id == "f0"
    assert (img.height, img.width) == IMAGE_SHAPE
    assert boxes
    for b in boxes:
        x1, y1, x2, y2 = b["bbox"]
        assert 0 <= x1 < x2 < img.width and 0 <= y1 < y2 < img.height


def test_yolo_to_boxes_converts_to_pixels_and_maps_class():
    objs = [{"object_id": "obj_0", "class_id": 3, "bbox_yolo": [0.5, 0.5, 0.2, 0.4]}]
    assert mi.yolo_to_boxes(objs, (100, 50), {}) == [
        {"class": "3", "bbox": [40, 15, 60, 35], "object_id": "obj_0", "class_id": 3}
    ]
    assert mi.yolo_to_boxes(objs, (100, 50), {3: "Car"})[0]["class"] == "Car"
    # hộp tràn mép được kẹp vào trong ảnh
    edge = [{"object_id": "obj_0", "class_id": 0, "bbox_yolo": [0.0, 1.0, 0.5, 0.5]}]
    assert mi.yolo_to_boxes(edge, (100, 50), {})[0]["bbox"] == [0, 38, 25, 49]


def test_load_split_frames(tmp_path):
    """Đọc đúng layout của data_splitter: <split>/images/*.jpg + <split>/labels/*.txt (YOLO)."""
    split = tmp_path / "kitti_clean_split" / "train"
    (split / "images").mkdir(parents=True)
    (split / "labels").mkdir()
    Image.new("RGB", (100, 50)).save(split / "images" / "000015_png.rf.abc.jpg")
    (split / "labels" / "000015_png.rf.abc.txt").write_text("2 0.5 0.5 0.2 0.4\n\n")
    Image.new("RGB", (100, 50)).save(split / "images" / "000016_png.rf.def.jpg")  # không có label -> bỏ qua
    frames = mi.load_split_frames(split, limit=10)
    assert [f[0] for f in frames] == ["000015"]
    assert frames[0][2] == [{"class": "2", "bbox": [40, 15, 60, 35], "object_id": "obj_0", "class_id": 2}]
    assert mi.load_split_frames(tmp_path / "missing", limit=10) == []


def test_class_taxonomy_from_config():
    assert mi.class_taxonomy({"dataset": {"class_names": {}}}) is None
    assert mi.class_taxonomy({"dataset": {"class_names": {0: "Car", 1: "Van"}}}) == ["Car", "Van"]


def test_run_writes_images_and_json_reproducibly(tmp_path):
    cfg = _cfg(tmp_path)
    frames = [mi.make_demo_frame(f"demo_{i}", IMAGE_SHAPE, random.Random(i)) for i in range(3)]
    frames.append(("empty", Image.new("RGB", (IMAGE_SHAPE[1], IMAGE_SHAPE[0])), []))  # frame trống

    def run_once(tag):
        images, out = tmp_path / f"img_{tag}", tmp_path / f"out_{tag}"
        gt = mi.run(cfg, frames, images, out)
        return gt, images, out

    gt1, img1, out1 = run_once("a")
    gt2, _, out2 = run_once("b")

    assert set(gt1) >= {"spurious_box", "missing_box"}
    assert len(gt1["spurious_box"]) == 4  # frame trống vẫn chèn được hộp rác
    assert len(gt1["missing_box"]) == 3  # frame trống bị bỏ qua
    for name in gt1:
        assert sorted(p.name for p in (img1 / name).glob("*.png"))
        assert _sha(out1 / f"{name}.json") == _sha(out2 / f"{name}.json")

    sample = Image.open(img1 / "spurious_box" / "demo_0.png")
    assert sample.width == IMAGE_SHAPE[1] and sample.height > IMAGE_SHAPE[0] * 2


def test_run_handles_frame_with_different_shape(tmp_path):
    cfg = _cfg(tmp_path)
    frames = [("small", Image.new("RGB", (200, 100)), [{"class": "Car", "bbox": [10, 10, 50, 50]}])]
    gt = mi.run(cfg, frames, tmp_path / "img", tmp_path / "out")
    x1, y1, x2, y2 = gt["spurious_box"][0]["injected_box"]["bbox"]
    assert x2 < 200 and y2 < 100


def test_main_cli_demo(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.yaml"
    import yaml

    cfg = _cfg(tmp_path)
    cfg["injector_settings"]["images_dir"] = str(tmp_path / "images")
    cfg["injector_settings"]["output_dir"] = str(tmp_path / "out")
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr("sys.argv", ["main_injector", "--config", str(cfg_path), "--num-frames", "2", "--demo"])
    mi.main()
    assert (tmp_path / "out" / "spurious_box.json").exists()
    assert len(list((tmp_path / "images" / "missing_box").glob("*.png"))) == 2
