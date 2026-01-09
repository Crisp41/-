from torch import nn


class TuduiLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.location_loss = nn.MSELoss()
        # self.class_loss = nn.CrossEntropyLoss()

    def forward(self, predicts, targets):
        predict_locations = predicts[:, 0:4]
        # predict_class = predicts[:, 4:8]
        target_location = targets[:, 0:4]
        # target_class = targets[:, 4 ].long()

        loss_locations = self.location_loss(predict_locations,  target_location)
        # loss_class = self.class_loss(predict_class, target_class)

        # loss = loss_locations + loss_class
        return loss_locations
        