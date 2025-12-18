import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用之前定义好的基础编码器
from models import TextEncoder, NetworkEncoder, TemporalEncoder

class AttentionFusion(nn.Module):
    def __init__(self, common_dim=64):
        super(AttentionFusion, self).__init__()
        
        # 1. 特征提取器
        self.text_enc = TextEncoder(hidden_dim=common_dim)     # 384 -> 64
        self.net_enc = NetworkEncoder(hidden_dim=common_dim)   # 4 -> 64 (注意这里统一维度)
        self.time_enc = TemporalEncoder(hidden_dim=common_dim) # 24 -> 64 (注意这里统一维度)
        
        # 2. 注意力机制 (简单的加性注意力)
        # 输入: (Batch, 3, 64) -> 输出权重: (Batch, 3, 1)
        self.attention_fc = nn.Sequential(
            nn.Linear(common_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
        
        # 3. 预测层
        self.predictor = nn.Sequential(
            nn.Linear(common_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 5) # 预测5个人格
        )

    def forward(self, x_text, x_net, x_time):
        # --- 步骤1: 获取各模态特征 ---
        h_text = self.text_enc(x_text)  # (Batch, 64)
        h_net = self.net_enc(x_net)     # (Batch, 64)
        h_time = self.time_enc(x_time)  # (Batch, 64)
        
        # --- 步骤2: 堆叠特征 ---
        # 形状变为 (Batch, 3, 64)，其中 3 代表三个模态
        stack = torch.stack([h_text, h_net, h_time], dim=1)
        
        # --- 步骤3: 计算注意力权重 ---
        # 计算每个模态的得分
        attn_scores = self.attention_fc(stack) # (Batch, 3, 1)
        # 归一化为概率 (权重和为1)
        attn_weights = F.softmax(attn_scores, dim=1) 
        
        # --- 步骤4: 加权求和 ---
        # (Batch, 3, 1) * (Batch, 3, 64) -> Sum dim=1 -> (Batch, 64)
        # 这样融合后的向量包含了加权后的信息
        fused_feat = torch.sum(stack * attn_weights, dim=1)
        
        # --- 步骤5: 预测 ---
        output = self.predictor(fused_feat)
        
        return output, attn_weights # 返回权重以便后续分析可视化