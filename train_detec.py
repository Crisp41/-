import time
import torch
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from model import tuduiModel
from yolo_dataset import YOLODataset
from loss import TuduiLoss


if __name__ == '__main__':

    # ================= 数据集 =================
    train_dataset = YOLODataset(
        r'D:\baidunetdiskdownload\HelmetDataset-YOLO-Train\images',
        r'D:\baidunetdiskdownload\HelmetDataset-YOLO-Train\labels',
        transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
        ]),
        None
    )

    test_dataset = YOLODataset(
        r"D:\baidunetdiskdownload\HelmetDataset-YOLO-Val\HelmetDataset-YOLO-Val\images",
        r"D:\baidunetdiskdownload\HelmetDataset-YOLO-Val\HelmetDataset-YOLO-Val\labels",
        transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
        ]),
        None
    )

    train_size = int(len(train_dataset))
    test_size = int(len(test_dataset))

    train_data_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_data_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    print("训练集的长度为{}".format(len(train_dataset)))
    print("测试集的长度为{}".format(len(test_dataset)))

    # ================= 网络模型 =================
    tudui = tuduiModel()
    tudui.train()

    # ================= loss =================
    loss_fn = TuduiLoss()

    # ================= optimizer =================
    learning_rate = 1e-4
    optimizer = torch.optim.Adam(tudui.parameters(), lr=learning_rate)

    # ================= 训练参数 =================
    total_train_step = 0
    total_test_step = 0
    epoch = 10

    writer = SummaryWriter("../logs_detect")
    start_time = time.time()

    # ================= 训练开始 =================
    for i in range(epoch):
        print("————第{}轮训练开始————".format(i + 1))

        # -------- train --------
        tudui.train()
        for data in train_data_loader:
            imgs, targets = data      # imgs:[B,3,448,448] targets:[B,4]

            outputs = tudui(imgs)
            loss = loss_fn(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_train_step += 1
            if total_train_step % 100 == 0:
                end_time = time.time()
                print(end_time - start_time)
                print("训练次数：{}，Loss：{}".format(total_train_step, loss.item()))
                writer.add_scalar("train_loss", loss.item(), total_train_step)

        # -------- test --------
        tudui.eval()
        total_test_loss = 0.0

        with torch.no_grad():
            for data in test_data_loader:
                imgs, targets = data

                outputs = tudui(imgs)
                loss = loss_fn(outputs, targets)
                total_test_loss += loss.item()


        print("整体测试集上的Loss：{}".format(total_test_loss))

        writer.add_scalar("test_loss", total_test_loss, total_test_step)
        total_test_step += 1

        # -------- save --------
        torch.save(tudui.state_dict(), "results/pth/tudui_detect_{}.pth".format(i))
        print("模型已保存")

    writer.close()
