import torch
import torch.nn.functional as F
import xml.etree.ElementTree as ET

from torch.utils.data import Dataset
from pathlib import Path

from src.hough.hough_target import generate_hough_target, is_semantic_line

class EventDataset(Dataset):
    def __init__(self, root_dir, event_clip):
        self.root_dir = Path(root_dir)
        self.event_clip = event_clip

        self.data = self.root_dir / "data"
        self.annotation = self.root_dir / "annotations"

        self.annotations = {}
        annotation_paths = sorted(self.annotation.glob("o_*/annotations.xml"))
        for xml_path in annotation_paths:
            folder_name = xml_path.parent.name
            self.annotations[folder_name] = self.load_annotations(xml_path)

        # annotation이 있는 event_tensor만 수집
        self.event_paths = []
        all_event_paths = sorted(self.data.glob(
            "o_*/tensor_event/event_tensor_*.pt"
        ))

        for event_path in all_event_paths:
            folder_name = event_path.parent.parent.name
            timestamp = event_path.stem.replace("event_tensor_", "")

            if (folder_name in self.annotations and timestamp in self.annotations[folder_name]):
                self.event_paths.append(event_path)

    @staticmethod
    def load_annotations(xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        annotations = {}
        for image in root.findall("image"):
            image_name = image.get("name")
            timestamp = image_name.replace("vis_event_", "").replace(".png", "")

            lines = []
            for polyline in image.findall("polyline"):
                label_str = polyline.get("label")
                points_str = polyline.get("points")

                label = float(label_str.replace("line_", ""))

                points = []
                for point in points_str.split(";"):
                    x, y = map(float, point.split(","))
                    points.append([x, y])

                lines.append({"label" : label, "points" : points})

            annotations[timestamp] = lines

        return annotations

    def __len__(self):
        return len(self.event_paths)

    def __getitem__(self, idx):
        event_path = self.event_paths[idx]
        folder_name = event_path.parent.parent.name
        timestamp = event_path.stem.replace("event_tensor_", "")

        # event tensor load
        event = torch.load(
            event_path,
            map_location="cpu",
            weights_only = True
        )

        # 4채널 합산 ---> [1, 260, 346]
        count_map = event.sum(
            dim = 0,
            keepdim = True
        )

        event_input = torch.clamp(
            count_map.float(),
            min = 0,
            max = self.event_clip
        ) / self.event_clip

        event_input = F.interpolate(
            event_input.unsqueeze(0),
            size = (224, 224),
            mode = "area"
        ).squeeze(0)

        # 시각화용 이미지
        event_image = (event_input * 255).to(torch.uint8)

        # annotation 매칭
        annotation = self.annotations[folder_name][timestamp]

        original_h, original_w = count_map.shape[-2:]
        target_w = 224
        target_h = 224
        R = 112
        THETA = 100

        semantic_annotations = [anno for anno in annotation if is_semantic_line(anno)]
        gt_heatmap = generate_hough_target(
            annotations=semantic_annotations,
            original_w = original_w,
            original_h = original_h,
            target_w = target_w,
            target_h = target_h,
            R = R, THETA = THETA,
            target_label=None,
        )

        return {
            "count_map" : count_map,
            "event_input" : event_input,
            "event_image" : event_image,
            "annotation" : annotation,
            "gt_heatmap" : gt_heatmap,
            "file_name" : event_path.name,
            "folder_name" : folder_name
        }

def event_collate_fn(batch):
    return {
        "event_input": torch.stack(
            [sample["event_input"] for sample in batch]
        ),
        "gt_heatmap": torch.stack(
            [sample["gt_heatmap"] for sample in batch]
        ),
        "annotation": [sample["annotation"] for sample in batch],
        "file_name": [sample["file_name"] for sample in batch],
        "folder_name": [sample["folder_name"] for sample in batch]
    }