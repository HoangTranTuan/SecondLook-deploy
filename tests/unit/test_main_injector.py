"""Smoke test cho main_injector: chạy ra ảnh + JSON, và 2 lần cùng seed cùng checksum."""

import hashlib
import random

from PIL import Image

from src.injector import main_injector as mi

IMAGE_SHAPE = (375, 1242)


def _cfg(tmp_path):
    return {
        "dataset": {"image_shape": list(IMAGE_SHAPE), "raw_dir": str(tmp_path / "no_kitti")},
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


def test_parse_kitti_label_skips_dontcare(tmp_path):
    label = tmp_path / "000000.txt"
    label.write_text(
        "Car 0.00 0 1.5 100.5 150.2 200.7 250.9 1 1 1 1 1 1 0\n"
        "DontCare -1 -1 -10 0 0 10 10 -1 -1 -1 -1000 -1000 -1000 -10\n"
    )
    assert mi.parse_kitti_label(label) == [{"class": "Car", "bbox": [100, 150, 201, 251]}]


def test_load_kitti_frames(tmp_path):
    raw = tmp_path / "raw_kitti"
    (raw / "image_2").mkdir(parents=True)
    (raw / "label_2").mkdir()
    Image.new("RGB", (100, 50)).save(raw / "image_2" / "000000.png")
    (raw / "label_2" / "000000.txt").write_text("Car 0 0 0 1 2 30 40 0 0 0 0 0 0 0\n")
    Image.new("RGB", (100, 50)).save(raw / "image_2" / "000001.png")  # không có label -> bỏ qua
    frames = mi.load_kitti_frames(raw, limit=10)
    assert [f[0] for f in frames] == ["000000"]
    assert frames[0][2] == [{"class": "Car", "bbox": [1, 2, 30, 40]}]
    assert mi.load_kitti_frames(tmp_path / "missing", limit=10) == []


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
