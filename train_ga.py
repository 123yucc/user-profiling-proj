import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import numpy as np
import pickle
from models_advanced import IndependentPredictor
from ga_fusion import GeneticFusionOptimizer

# ================= 配置 =================
FEATURE_FILE = r'processed_features.pkl'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FOLDS = 5
EPOCHS = 40
# =======================================

def load_data():
    with open(FEATURE_FILE, 'rb') as f:
        data = pickle.load(f)
    return (torch.FloatTensor(data['X_text']), 
            torch.FloatTensor(data['X_network']), 
            torch.FloatTensor(data['X_temporal']), 
            torch.FloatTensor(data['y']))

def train_and_eval_ga():
    X_text, X_net, X_time, y = load_data()
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
    
    fold_maes = []
    
    print(">>> 开始训练：模糊语义增强 + 遗传算法融合")
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_text)):
        print(f"\n--- Fold {fold+1} / {FOLDS} ---")
        
        # 1. 准备数据
        train_dataset = TensorDataset(X_text[train_idx], X_net[train_idx], X_time[train_idx], y[train_idx])
        val_dataset = TensorDataset(X_text[val_idx], X_net[val_idx], X_time[val_idx], y[val_idx])
        
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        # 验证集一次性取出来，方便GA计算
        val_inputs = (X_text[val_idx].to(DEVICE), X_net[val_idx].to(DEVICE), X_time[val_idx].to(DEVICE))
        val_y_true = y[val_idx].numpy()
        
        # 2. 阶段一：神经网络训练 (Gradient Descent)
        model = IndependentPredictor().to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        model.train()
        for epoch in range(EPOCHS):
            for b_t, b_n, b_tm, b_y in train_loader:
                b_t, b_n, b_tm, b_y = b_t.to(DEVICE), b_n.to(DEVICE), b_tm.to(DEVICE), b_y.to(DEVICE)
                
                optimizer.zero_grad()
                p_t, p_n, p_tm = model(b_t, b_n, b_tm)
                
                # 损失函数：三个分支都要准确
                loss = criterion(p_t, b_y) + criterion(p_n, b_y) + criterion(p_tm, b_y)
                loss.backward()
                optimizer.step()
        
        # 3. 阶段二：遗传算法优化融合权重 (GA Optimization)
        model.eval()
        with torch.no_grad():
            # 获取验证集上三个分支的预测结果
            v_pt, v_pn, v_ptm = model(*val_inputs)
            # 转为numpy
            v_pt = v_pt.cpu().numpy()
            v_pn = v_pn.cpu().numpy()
            v_ptm = v_ptm.cpu().numpy()
            
        # 启动GA
        ga = GeneticFusionOptimizer(pop_size=20, generations=10)
        best_weights, best_mae = ga.optimize(v_pt, v_pn, v_ptm, val_y_true)
        
        print(f"   [GA Result] Fold {fold+1} 最佳权重: Text:{best_weights[0]:.2f}, Net:{best_weights[1]:.2f}, Time:{best_weights[2]:.2f}")
        print(f"   [GA Result] Fold {fold+1} MAE: {best_mae:.4f}")
        
        fold_maes.append(best_mae)
        
    print("\n================ 最终结果 ================")
    print(f"Fuzzy + GA 平均 MAE: {np.mean(fold_maes):.4f}")

if __name__ == "__main__":
    train_and_eval_ga()