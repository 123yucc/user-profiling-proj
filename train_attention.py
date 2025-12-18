import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import numpy as np
import pickle
from models_attention import AttentionFusion

# ================= 配置 =================
FEATURE_FILE = r'processed_features.pkl'
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 50
FOLDS = 5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# =======================================

def load_data():
    print(f"加载特征文件: {FEATURE_FILE}")
    with open(FEATURE_FILE, 'rb') as f:
        data = pickle.load(f)
    
    # 转换为 PyTorch Tensor
    X_text = torch.FloatTensor(data['X_text'])
    X_net = torch.FloatTensor(data['X_network'])
    X_time = torch.FloatTensor(data['X_temporal'])
    y = torch.FloatTensor(data['y']) # 5个人格分数
    
    return X_text, X_net, X_time, y

def train_one_fold(fold_idx, train_idx, val_idx, X_text, X_net, X_time, y):
    print(f"\n--- Fold {fold_idx+1} / {FOLDS} ---")
    
    # 1. 划分数据
    train_dataset = TensorDataset(X_text[train_idx], X_net[train_idx], X_time[train_idx], y[train_idx])
    val_dataset = TensorDataset(X_text[val_idx], X_net[val_idx], X_time[val_idx], y[val_idx])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 2. 初始化模型
    model = AttentionFusion().to(DEVICE) # 使用新模型
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss() # 回归任务用均方误差
    
    # 3. 训练循环
    best_mae = float('inf')
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            b_text, b_net, b_time, b_y = [t.to(DEVICE) for t in batch]
            
            optimizer.zero_grad()
            preds, _ = model(b_text, b_net, b_time) # 训练时不需要关注权重
            loss = criterion(preds, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # 4. 验证 (Validation)
        model.eval()
        val_mae = 0
        with torch.no_grad():
            for batch in val_loader:
                b_text, b_net, b_time, b_y = [t.to(DEVICE) for t in batch]
                preds, _ = model(b_text, b_net, b_time)
                # 计算 MAE (Mean Absolute Error) 作为评估指标
                val_mae += torch.abs(preds - b_y).sum().item()
        
        val_mae /= len(val_dataset) * 5 # 平均到每个用户、每个人格维度
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}: Train Loss {total_loss/len(train_loader):.4f} | Val MAE {val_mae:.4f}")
            
        if val_mae < best_mae:
            best_mae = val_mae
            
    print(f"Fold {fold_idx+1} Best MAE: {best_mae:.4f}")
    return best_mae

def main():
    X_text, X_net, X_time, y = load_data()
    print(f"数据加载完毕. 样本数: {len(y)}. 设备: {DEVICE}")
    
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
    
    fold_results = []
    
    # 开始交叉验证
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_text)):
        mae = train_one_fold(fold, train_idx, val_idx, X_text, X_net, X_time, y)
        fold_results.append(mae)
        
    print("\n================ 最终结果 ================")
    print(f"各折 MAE: {fold_results}")
    print(f"平均 MAE: {np.mean(fold_results):.4f}")

if __name__ == "__main__":
    main()