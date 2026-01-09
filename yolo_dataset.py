import os
import torch

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms



class YOLODataset(Dataset):
    def __init__(self, image_folder, label_folder, trasform, label_transform):
        self.imge_folder = image_folder
        self.label_folder = label_folder
        self.transform = trasform
        self.label_transform = label_transform
        self.image_names = os.listdir(self.imge_folder)
        # self.class_list = ["no helmet", "motor", "number", "with helmet"]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        img_name = self.image_names[index]
        img_path = os.path.join(self.imge_folder, img_name)
        image = Image.open(img_path).convert('RGB')

        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_path = os.path.join(self.label_folder, label_name)

        with open(label_path, "r", encoding="utf-8") as f:
            label_content = f.read()
        object_infos = label_content.strip().split("\n")

        info_list = object_infos[0].split(" ")  # 只取第一个目标

        center_x = float(info_list[1])
        center_y = float(info_list[2])
        width = float(info_list[3])
        height = float(info_list[4])

        target = torch.tensor(
            [center_x, center_y, width, height],
            dtype=torch.float32
        )

        if self.transform is not None:
            image = self.transform(image)
        return image, target


if __name__ == '__main__':
    train_dataset = YOLODataset(
        r'D:\baidunetdiskdownload\HelmetDataset-YOLO-Train\images',
        r'D:\baidunetdiskdownload\HelmetDataset-YOLO-Train\labels',
        transforms.ToTensor(),
        None
    )
    print(len(train_dataset))
    print(train_dataset[11])
