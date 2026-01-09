import torch
from torchvision import transforms
from PIL import Image, ImageDraw

from model import tuduiModel

if __name__ == '__main__':

    # 1. 加载模型参数（选准确率高的那轮）
    tudui = tuduiModel()
    tudui.load_state_dict(torch.load("", map_location="cpu", weights_only=True))
    tudui.eval()

    image_path = r"D:\baidunetdiskdownload\HelmetDataset-YOLO-Val\HelmetDataset-YOLO-Val\images\new28.png"
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    transform = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor()
    ])

    img_tensor = transform(image).unsqueeze(0)

    # 3. 推理
    with torch.no_grad():
        output = tudui(img_tensor)[0]   # [4]


    center_x, center_y, bond_width, bond_height = output[0:4]
    center_x = torch.clamp(center_x, 0, 1).item()
    center_y = torch.clamp(center_y, 0, 1).item()
    bond_width = torch.clamp(bond_width, 0, 1).item()
    bond_height = torch.clamp(bond_height, 0, 1).item()


    # 还原到原图尺寸
    center_x = center_x * width
    center_y = center_y * height
    bond_width = bond_width * width
    bond_height = bond_height * height

    xmin = max(0, center_x - bond_width / 2)
    ymin = max(0, center_y - bond_height / 2)
    xmax = min(width, center_x + bond_width / 2)
    ymax = min(height, center_y + bond_height / 2)

    # 5. 画框
    draw = ImageDraw.Draw(image)
    draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=3)

    image.save("results/pic/result.jpg")
    print("检测结果已保存：result.jpg")
