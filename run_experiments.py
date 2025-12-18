import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import numpy as np
import pickle
import pandas as pd
from models import MultimodalFusion

# ================= 配置 =================
FEATURE_FILE = r'processed_features.pkl'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FOLDS = 5
EPOCHS = 30 # 对比实验可以稍微减少轮数以节省时间
# =======================================

def load_data():
    with open(FEATURE_FILE, 'rb') as f:
        data = pickle.load(f)
    return (torch.FloatTensor(data['X_text']), 
            torch.FloatTensor(data['X_network']), 
            torch.FloatTensor(data['X_temporal']), 
            torch.FloatTensor(data['y']))

def train_experiment(exp_name, mask_config, X_text, X_net, X_time, y):
    """
    mask_config: 一个字典，指示哪些模态需要被"屏蔽" (置为0)
    {'text': True, 'net': False, 'time': False} 代表只保留Text
    """
    print(f"\n>>> 正在运行实验: {exp_name}")
    
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
    fold_maes = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_text)):
        # 准备数据
        train_dataset = TensorDataset(X_text[train_idx], X_net[train_idx], X_time[train_idx], y[train_idx])
        val_dataset = TensorDataset(X_text[val_idx], X_net[val_idx], X_time[val_idx], y[val_idx])
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        model = MultimodalFusion().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        # 训练
        model.train()
        for epoch in range(EPOCHS):
            for b_text, b_net, b_time, b_y in train_loader:
                b_text, b_net, b_time, b_y = b_text.to(DEVICE), b_net.to(DEVICE), b_time.to(DEVICE), b_y.to(DEVICE)
                
                # === 关键：应用 Mask (模拟缺失模态) ===
                if not mask_config['text']: b_text = torch.zeros_like(b_text)
                if not mask_config['net']:  b_net = torch.zeros_like(b_net)
                if not mask_config['time']: b_time = torch.zeros_like(b_time)
                
                optimizer.zero_grad()
                preds = model(b_text, b_net, b_time)
                loss = criterion(preds, b_y)
                loss.backward()
                optimizer.step()
        
        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for b_text, b_net, b_time, b_y in val_loader:
                b_text, b_net, b_time, b_y = b_text.to(DEVICE), b_net.to(DEVICE), b_time.to(DEVICE), b_y.to(DEVICE)
                
                # 验证时也要 Mask
                if not mask_config['text']: b_text = torch.zeros_like(b_text)
                if not mask_config['net']:  b_net = torch.zeros_like(b_net)
                if not mask_config['time']: b_time = torch.zeros_like(b_time)
                
                preds = model(b_text, b_net, b_time)
                val_loss += torch.abs(preds - b_y).sum().item() # MAE
        
        fold_mae = val_loss / (len(val_dataset) * 5)
        fold_maes.append(fold_mae)
        
    avg_mae = np.mean(fold_maes)
    print(f"   {exp_name} 完成 | 平均 MAE: {avg_mae:.4f}")
    std_mae = np.std(fold_maes) # 计算标准差
    return avg_mae, std_mae     # 返回两个值

def main():
    X_text, X_net, X_time, y = load_data()
    
    # 定义实验
    experiments = {
        "E1": ("Text Only",       {'text': True,  'net': False, 'time': False}),
        "E2": ("Network Only",    {'text': False, 'net': True,  'time': False}),
        "E3": ("Text + Network",  {'text': True,  'net': True,  'time': False}),
        "E4": ("Full (Ours)",     {'text': True,  'net': True,  'time': True})
    }
    
    results = {}
    baseline_mae = None # 用于存储 E1 的结果作为基准
    
    print(f"{'ID':<5} | {'Experiment':<20} | {'MAE':<15} | {'Improvement'}")
    print("-" * 60)

    for exp_id, (exp_name, config) in experiments.items():
        # 获取 平均值 和 标准差
        avg_mae, std_mae = train_experiment(f"{exp_id}: {exp_name}", config, X_text, X_net, X_time, y)
        
        # 如果是 E1，将其设为基准
        if exp_id == "E1":
            baseline_mae = avg_mae
            improvement = 0.0
        else:
            # 计算提升百分比：(基准 - 当前) / 基准
            # 因为 MAE 越低越好，所以 (Baseline - Current) > 0 代表提升
            improvement = (baseline_mae - avg_mae) / baseline_mae * 100
            
        results[exp_id] = {
            "name": exp_name,
            "mae": avg_mae,
            "std": std_mae,
            "imp": improvement
        }

    print("-" * 75)
    print(f"{'ID':<4} {'Method':<20} {'MAE (Mean ± Std)':<25} {'Improvement (Δ)'}")
    print("-" * 75)
    
    for exp_id, res in results.items():
        # 格式化输出：例如 0.5897 ± 0.0045
        mae_str = f"{res['mae']:.4f} ± {res['std']:.4f}"
        
        # 格式化提升：例如 +1.88%
        if res['imp'] == 0:
            imp_str = "-"
        else:
            imp_str = f"+{res['imp']:.2f}%"
            
        print(f"{exp_id:<4} {res['name']:<20} {mae_str:<25} {imp_str}")
    print("-" * 75)

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()