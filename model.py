import torch
import torch.nn as nn
import timm

class PestClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout=0.0):
        super().__init__()
        self.backbone = timm.create_model(
            model_name, pretrained=False,
            num_classes=0, global_pool="avg"
        )
        feat = self.backbone.num_features
        self.head = nn.Sequential(
            nn.BatchNorm1d(feat),
            nn.Dropout(dropout),
            nn.Linear(feat, 512),
            nn.SiLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.head(self.backbone(x))