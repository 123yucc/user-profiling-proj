import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. 定义模糊噪声层 (Fuzzy Noise Layer)
class FuzzyLayer(nn.Module):
    def __init__(self, sigma=0.05):
        super(FuzzyLayer, self).__init__()
        self.sigma = sigma

    def forward(self, x):
        # 只在训练时加噪声，测试时保持确定性 (类似 Dropout)
        if self.training and self.sigma > 0:
            noise = torch.randn_like(x) * self.sigma
            return x + noise
        return x

# 2. 改进后的文本编码器
class FuzzyTextEncoder(nn.Module):
    def __init__(self, input_dim=384, hidden_dim=64, fuzzy_sigma=0.1):
        super(FuzzyTextEncoder, self).__init__()
        
        # 引入模糊层
        self.fuzzy = FuzzyLayer(sigma=fuzzy_sigma)
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, hidden_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.fuzzy(x) # 先进行模糊化扰动
        return self.fc(x)

# 其他编码器保持不变...
class NetworkEncoder(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32):
        super(NetworkEncoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 16), nn.ReLU(),
            nn.Linear(16, hidden_dim), nn.ReLU()
        )
    def forward(self, x): return self.fc(x)

class TemporalEncoder(nn.Module):
    def __init__(self, input_dim=24, hidden_dim=32):
        super(TemporalEncoder, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 8, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.Flatten(),
            nn.Linear(8 * 12, hidden_dim), nn.ReLU()
        )
    def forward(self, x):
        x = x.unsqueeze(1)
        return self.cnn(x)

# 3. 基础预测模型 (用于GA之前的独立训练)
# 注意：这里我们不再直接做融合预测，而是返回三个分支的特征，交给GA去融合
class IndependentPredictor(nn.Module):
    def __init__(self):
        super(IndependentPredictor, self).__init__()
        self.text_enc = FuzzyTextEncoder() # 使用模糊版
        self.net_enc = NetworkEncoder()
        self.time_enc = TemporalEncoder()
        
        # 为每个模态单独做一个小的预测头，算出初步分数
        self.text_head = nn.Linear(64, 5)
        self.net_head = nn.Linear(32, 5)
        self.time_head = nn.Linear(32, 5)

    def forward(self, x_text, x_net, x_time):
        h_text = self.text_enc(x_text)
        h_net = self.net_enc(x_net)
        h_time = self.time_enc(x_time)
        
        # 输出三个模态各自对人格的预测结果 (Batch, 5)
        pred_text = self.text_head(h_text)
        pred_net = self.net_head(h_net)
        pred_time = self.time_head(h_time)
        
        return pred_text, pred_net, pred_time