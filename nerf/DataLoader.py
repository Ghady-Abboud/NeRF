import json
from pathlib import Path
import numpy as np
from PIL import Image

class DataLoader:
    """A class for loading images and camera poses"""
    def __init__(self, data_dir, split="train", downscale=1):
        if split not in {"train", "val", "test"} or downscale < 1:
            raise ValueError("Use train/val/test and an integer downscale >= 1.")
        self.data_dir = Path(data_dir)
        self.split = split
        self.downscale = downscale
        self.metadata = self.__load_metadata()
        self.frames = self.metadata["frames"]
        self.img_batch = {}
        print(f"Found {len(self.frames)} {split} images")

    def __load_metadata(self):
        metadata_path = self.data_dir / f"transforms_{self.split}.json"
        with metadata_path.open() as f:
            return json.load(f)

    def load_images(self, max_images=None):
        for i, frame in enumerate(self.frames[:max_images]):
            image_path = self.data_dir / (frame["file_path"] + ".png")
            with Image.open(image_path) as img:
                img = img.convert("RGBA")
                if self.downscale != 1:
                    size = (max(1, img.width // self.downscale),
                            max(1, img.height // self.downscale))
                    img = img.resize(size, Image.Resampling.LANCZOS)
                rgba = np.asarray(img, dtype=np.float32) / 255.0
                camera_to_world = np.array(frame["transform_matrix"], dtype=np.float32)
                self.img_batch[i] = (rgba, camera_to_world)
        return self.img_batch

    def get_camera_angle(self):
        return self.metadata.get("camera_angle_x", None)
