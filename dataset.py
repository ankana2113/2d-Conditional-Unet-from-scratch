import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

COLOR2IDX = {
  "red": 0, "blue": 1, "green": 2, "yellow": 3, "orange": 4, "purple": 5,
  "cyan": 6, "magenta": 7
}


class PolygonColorDataset(Dataset):
    def __init__(self, data_dir):
        with open(os.path.join(data_dir, "data.json")) as f:
            self.mapping = json.load(f)
        self.inputs_path = os.path.join(data_dir, "inputs")
        self.outputs_path = os.path.join(data_dir, "outputs")
        self.transform = transforms.Compose([
              transforms.Resize((64, 64)),
              transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.mapping)

    def __getitem__(self, idx):
        item = self.mapping[idx]
        input_img = Image.open(os.path.join(self.inputs_path, item["input_polygon"])).convert("RGB")
        output_img = Image.open(os.path.join(self.outputs_path, item["output_image"])).convert("RGB")
        color_idx = COLOR2IDX[item["colour"].lower()]

        return {
              "input_polygon": self.transform(input_img),
              "output_image": self.transform(output_img),
              "colour": torch.tensor(color_idx)
        }
