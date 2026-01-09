import os
import torch
import xmltodict

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms



class VOCDataset(Dataset):
    def __init__(self, image_folder, label_folder, trasform, label_transform):
        self.imge_folder = image_folder
        self.label_folder = label_folder
        self.transform = trasform
        self.label_transform = label_transform
        self.image_names = os.listdir(self.imge_folder)
        self.class_list = ["no helmet", "motor", "number", "with helmet"]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):
        img_name = self.image_names[index]
        img_path = os.path.join(self.imge_folder, img_name)
        image = Image.open(img_path).convert('RGB')

        # FIX: split(",")会返回list；这里要取文件名主干再拼.xml
        label_name = os.path.splitext(img_name)[0] + ".xml"
        label_path = os.path.join(self.label_folder, label_name)

        with open(label_path, "r", encoding="utf-8") as f:
            label_content = f.read()
        label_dict = xmltodict.parse(label_content)

        objects = label_dict["annotation"]["object"]
        # FIX: 只有一个object时xmltodict会给dict，统一转成list
        if isinstance(objects, dict):
            objects = [objects]

        target = []
        for object in objects:
            object_name = object["name"]
            object_class_id = self.class_list.index(object_name)

            bnd = object["bndbox"]
            object_xmax = float(bnd["xmax"])
            object_ymax = float(bnd["ymax"])
            object_xmin = float(bnd["xmin"])
            object_ymin = float(bnd["ymin"])

            target.extend([object_class_id, object_xmax, object_ymax, object_xmin, object_ymin])

        target = torch.tensor(target)

        if self.transform is not None:
            image = self.transform(image)

        # FIX: 你构造的是target，但返回了label_content
        return image, target


if __name__ == '__main__':
    train_dataset = VOCDataset(
        r'D:\baidunetdiskdownload\HelmetDataset-VOC\train\images',
        r'D:\baidunetdiskdownload\HelmetDataset-VOC\train\labels',
        transforms.ToTensor(),  # 注意是 transform.ToTensor()
        None
    )
    print(len(train_dataset))
    print(train_dataset[0][0].shape, train_dataset[0][1].shape)
