import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import vgg16,VGG16_Weights
from yolo_dataset import YOLODataset
from loss import TuduiLoss

class tuduiModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.feature_extra = vgg16(weights=VGG16_Weights.DEFAULT).features  # 采用预训练模型效果更好
            self.fc_layers = nn.Sequential(
                nn.Flatten(),
                nn.Linear(512*14*14, 4096),
                nn.ReLU(),
                nn.Linear(4096, 1024),
                nn.ReLU(),
                nn.Linear(1024, 4),
            )


        def forward(self, x):
            x = self.feature_extra(x)
            x = self.fc_layers(x)
            x = torch.sigmoid(x) # 归一化，使输出更加平缓
            return x

if __name__ =='__main__':
     model = tuduiModel()
     model.eval()

     x = torch.rand(1, 3, 448, 448)
     with torch.no_grad():
          y = model(x)
     print(y.shape)

     dataset = YOLODataset(r'D:\baidunetdiskdownload\HelmetDataset-YOLO-Train\images',
                           r'D:\baidunetdiskdownload\HelmetDataset-YOLO-Train\labels',
                           transforms.Compose([
                               transforms.Resize((448, 448)),
                               transforms.ToTensor(),
                           ]),
                           None)

     image, target = dataset[0]
     print("image shape:", image.shape)
     print("target shape:", target.shape)
     print("target:", target)

     with torch.no_grad():
         output = model(image.unsqueeze(0))
         print("real output shape:", output.shape)
         print("real output:", output)

     loss_fn = TuduiLoss()
     out = model(image.unsqueeze(0))  # [1,4]
     tgt = target.unsqueeze(0)  # [1,4]
     loss = loss_fn(out, tgt)
     print("loss:", loss.item())