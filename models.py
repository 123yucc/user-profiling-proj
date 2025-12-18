import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. 文本分支：处理 Sentence-BERT 的 384维向量
class TextEncoder(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=64):
        super(TextEncoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.fc(x)

# 2. 网络分支：处理 4维 拓扑特征
class NetworkEncoder(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32):
        super(NetworkEncoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.fc(x)

# 3. 时序分支：处理 24维 时间分布 (使用1D卷积捕捉相邻时间段的关系)
class TemporalEncoder(nn.Module):
    def __init__(self, input_dim=24, hidden_dim=32):
        super(TemporalEncoder, self).__init__()
        # 输入形状需为 (Batch, 1, 24)
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), # 24 -> 12
            nn.Flatten(),
            nn.Linear(8 * 12, hidden_dim), # 96 -> 32
            nn.ReLU()
        )

    def forward(self, x):
        # 增加一个通道维度: (Batch, 24) -> (Batch, 1, 24)
        x = x.unsqueeze(1)
        return self.cnn(x)

# 4. 融合模型：整合以上三个分支
class MultimodalFusion(nn.Module):
    def __init__(self):
        super(MultimodalFusion, self).__init__()
        
        self.text_enc = TextEncoder()      # out: 64
        self.net_enc = NetworkEncoder()    # out: 32
        self.time_enc = TemporalEncoder()  # out: 32
        
        # 融合后的维度: 64 + 32 + 32 = 128
        self.fusion_dim = 64 + 32 + 32
        
        self.predictor = nn.Sequential(
            nn.Linear(self.fusion_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 5)
        )

    def forward(self, x_text, x_net, x_time, return_features=False):
        
        h_text = self.text_enc(x_text)
        h_net = self.net_enc(x_net)
        h_time = self.time_enc(x_time)
        
        h_fused = torch.cat([h_text, h_net, h_time], dim=1)
        
        output = self.predictor(h_fused)
        
        if return_features:
            return output, h_fused
        else:
            return output