import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from models import MultimodalFusion

# ================= 配置 =================
FEATURE_FILE = r'processed_features.pkl'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_CLUSTERS = 3  # 把用户分为几类
# =======================================

# 设置中文字体 (防止matplotlib乱码)
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

def analyze_personas():
    # 1. 加载数据
    print("正在加载数据...")
    with open(FEATURE_FILE, 'rb') as f:
        data = pickle.load(f)
    
    X_text = torch.FloatTensor(data['X_text']).to(DEVICE)
    X_net = torch.FloatTensor(data['X_network']).to(DEVICE)
    X_time = torch.FloatTensor(data['X_temporal']).to(DEVICE)
    y = torch.FloatTensor(data['y']).to(DEVICE)
    
    # 2. 训练一个最终模型 (在所有数据上)
    print("正在训练最终画像提取模型...")
    model = MultimodalFusion().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(50): # 训练50轮快速收敛
        optimizer.zero_grad()
        preds = model(X_text, X_net, X_time)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
    
    print("模型准备就绪，开始提取用户画像向量...")
    
    # 3. 提取融合特征 (User Embeddings)
    model.eval()
    with torch.no_grad():
        _, fused_features = model(X_text, X_net, X_time, return_features=True)
        user_embeddings = fused_features.cpu().numpy()
        true_labels = data['y'] # 真实人格分数
    
    # 4. K-Means 聚类
    print(f"正在进行聚类 (K={N_CLUSTERS})...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42)
    cluster_ids = kmeans.fit_predict(user_embeddings)
    
    # 5. t-SNE 降维可视化
    print("正在绘制 t-SNE 分布图...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_embedded = tsne.fit_transform(user_embeddings)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=X_embedded[:,0], y=X_embedded[:,1], hue=cluster_ids, palette='viridis', s=100)
    plt.title('基于多模态融合特征的用户画像聚类 (t-SNE)')
    plt.savefig('user_clusters.png', dpi=300)
    print(">> 图表已保存为 user_clusters.png")
    
    # 6. 生成画像报告 (分析每一类的特征)
    print("\n========= 用户画像分析报告 =========")
    # 将聚类结果和原始特征拼回去分析
    df_analysis = pd.DataFrame(true_labels, columns=['外向性', '神经质', '宜人性', '尽责性', '开放性'])
    df_analysis['Cluster'] = cluster_ids
    
    # 另外加入网络特征均值用于分析
    net_raw = data['X_network'] # 归一化后的网络特征
    df_analysis['网络规模'] = net_raw[:, 0]
    df_analysis['中介中心性'] = net_raw[:, 1]
    
    for c_id in range(N_CLUSTERS):
        cluster_data = df_analysis[df_analysis['Cluster'] == c_id]
        print(f"\n[ 群体 {c_id} ] - 人数: {len(cluster_data)}")
        
        # 计算该群体的平均人格得分
        means = cluster_data.mean()
        
        # 规则生成描述
        desc = []
        if means['外向性'] > df_analysis['外向性'].mean(): desc.append("社交活跃")
        else: desc.append("相对内向")
        
        if means['神经质'] > df_analysis['神经质'].mean(): desc.append("情绪波动大")
        else: desc.append("情绪稳定")
            
        if means['网络规模'] > df_analysis['网络规模'].mean(): desc.append("网络中心度高")
        
        print(f"   > 关键词: {', '.join(desc)}")
        print(f"   > 平均特征: 外向:{means['外向性']:.2f}, 神经:{means['神经质']:.2f}, 开放:{means['开放性']:.2f}")

if __name__ == "__main__":
    analyze_personas()