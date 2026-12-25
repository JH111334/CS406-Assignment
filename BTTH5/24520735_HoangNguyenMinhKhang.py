import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET


lab = Path("/kaggle/working")
classes = ("with_mask", "without_mask")


def prepare_dataset(source):
    """Bỏ ảnh trùng, chia tập và đổi nhãn XML sang YOLO"""
    groups = defaultdict(list)
    for annotation in sorted((source / "annotations").glob("*.xml")):
        root = ET.parse(annotation).getroot()
        path = source / "images" / root.findtext("filename")
        fingerprint = sha256(path.read_bytes()).hexdigest()
        groups[fingerprint].append((root, path))
    assert sum(len(rows) for rows in groups.values()) == 853

    # Bỏ cả ảnh để tránh coi mặt đeo sai là nền
    kinds = defaultdict(list)
    for fingerprint, matches in sorted(groups.items()):
        if any(node.findtext("name") == "mask_weared_incorrect"
               for root, _ in matches for node in root.findall("object")):
            continue
        root, path = matches[0]
        labels = tuple(sorted({obj.findtext("name") for obj in root.findall("object")}))
        kinds[labels].append((root, path, fingerprint))

    # Chia theo nhóm ảnh có một lớp và ảnh có cả hai lớp
    rng = random.Random(42)
    splits = {label: [] for label in ("train", "val", "test")}
    for _, entries in sorted(kinds.items()):
        rng.shuffle(entries)
        n = round(0.15 * len(entries))
        splits["val"].extend(entries[:n])
        splits["test"].extend(entries[n:2*n])
        splits["train"].extend(entries[2*n:])
    assert [len(entries) for entries in splits.values()] == [527, 113, 113]

    dataset = lab / "dataset"
    with (lab / "splits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "image", "sha256", "with_mask", "without_mask"])
        for split, entries in splits.items():
            images = dataset / "images" / split
            labels = dataset / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            for root, path, fingerprint in sorted(entries, key=lambda row: row[1].name):
                (images / path.name).symlink_to(path)
                width, height = (int(root.findtext("size/"+k)) for k in ("width", "height"))
                counts = [0, 0]
                lines = []
                for obj in root.findall("object"):
                    i = classes.index(obj.findtext("name"))
                    x1, y1, x2, y2 = (int(obj.findtext("bndbox/"+k))
                                      for k in ("xmin", "ymin", "xmax", "ymax"))
                    x1, y1 = max(0, x1-1), max(0, y1-1)
                    x2, y2 = min(width, x2), min(height, y2)
                    assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                    xywh = ((x1+x2)/(2*width), (y1+y2)/(2*height),
                            (x2-x1)/width, (y2-y1)/height)
                    lines.append(str(i) + " " + " ".join(f"{v:.9f}" for v in xywh))
                    counts[i] += 1
                (labels / (path.stem+".txt")).write_text("\n".join(lines)+"\n", encoding="utf-8")
                writer.writerow([split, path.name, fingerprint, *counts])
    split_sha = sha256((lab / "splits.csv").read_bytes()).hexdigest()
    assert split_sha == "866a2230464d58b8e516b049d715cbb16f7a41a92040916070fb6359d9c75007", split_sha
    data = dataset / "data.yaml"
    data.write_text(
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: with_mask\n  1: without_mask\n", encoding="utf-8",
    )
    return data


def save_metrics(path, metrics):
    """Đổi số NumPy sang số Python trước khi ghi JSON"""
    text = json.dumps(metrics, indent=2, default=lambda value: value.item())
    path.write_text(text, encoding="utf-8")


def main():
    import torch
    from ultralytics import YOLO

    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    gpu = torch.cuda.get_device_name(0)
    source = next(p.parent for p in Path("/kaggle/input").rglob("annotations")
                  if (p.parent / "images").is_dir())
    data = prepare_dataset(source)
    results = lab / "artifacts"
    model = YOLO("yolo11n.pt")
    model.train(data=str(data), imgsz=640, epochs=100, batch=16, patience=20,
                optimizer="auto", seed=42, amp=True, device=0, workers=2,
                project=str(results), name="train", plots=True)

    # Dùng checkpoint tốt nhất trên validation để chấm test
    best = Path(model.trainer.best)
    detector = YOLO(best)
    test = detector.val(data=str(data), split="test", imgsz=640, batch=16, device=0,
                        project=str(results), name="test", plots=True)
    metrics = {
        "gpu": gpu,
        "checkpoint": best.relative_to(lab).as_posix(),
        "epochs_run": model.trainer.epoch + 1,
        "test": test.summary(),
        "map50": float(test.box.map50),
        "map50_95": float(test.box.map),
        "precision": float(test.box.mp),
        "recall": float(test.box.mr),
    }
    save_metrics(results / "test_metrics.json", metrics)


if __name__ == "__main__":
    main()
