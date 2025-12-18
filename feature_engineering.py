import pandas as pd
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MinMaxScaler
from data_loader import load_and_preprocess_data

# =================配置区域=================
DATA_PATH = r'dataset/mypersonality_final.csv' 
OUTPUT_FILE = r'processed_features.pkl'
# =========================================

def extract_features():
    # 1. 加载原始数据
    df = load_and_preprocess_data(DATA_PATH)
    if df is None:
        return

    print("\n>>> 开始特征提取...")

    # ================= 模态 1: 文本语义 (Text) =================
    print("1. 正在提取文本特征 (Sentence-BERT)... 这可能需要几分钟...")
    # 加载预训练模型 
    text_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    text_features = []
    for index, row in df.iterrows():
        statuses = row['STATUS']
        # 如果用户没有状态，给一个全0向量 (极少情况)
        if not statuses or len(statuses) == 0:
            embedding = np.zeros(384) 
        else:
            # 编码该用户的所有状态
            embeddings = text_model.encode(statuses)
            # 取平均值作为该用户的文本表示
            embedding = np.mean(embeddings, axis=0)
        
        text_features.append(embedding)
    
    X_text = np.array(text_features)
    print(f"   文本特征形状: {X_text.shape} (Users, 384)")

    # ================= 模态 2: 网络拓扑 (Network) =================
    print("2. 正在提取网络特征...")
    net_cols = ['NETWORKSIZE', 'BETWEENNESS', 'DENSITY', 'TRANSITIVITY']
    X_network_raw = df[net_cols].values
    
    # 归一化 (Min-Max Scaling) -> 映射到 0-1 之间
    scaler = MinMaxScaler()
    X_network = scaler.fit_transform(X_network_raw)
    print(f"   网络特征形状: {X_network.shape} (Users, 4)")

    # ================= 模态 3: 行为时序 (Temporal) =================
    print("3. 正在提取时序特征 (24小时活跃分布)...")
    temporal_features = []
    
    for index, row in df.iterrows():
        dates = row['DATE']
        # 初始化24小时的计数桶
        hour_counts = np.zeros(24)
        
        valid_dates = [d for d in dates if not pd.isnull(d)]
        
        if valid_dates:
            for d in valid_dates:
                hour_counts[d.hour] += 1
            
            # 归一化：转为概率分布 (和为1)
            total_posts = sum(hour_counts)
            if total_posts > 0:
                hour_counts = hour_counts / total_posts
        
        temporal_features.append(hour_counts)
    
    X_temporal = np.array(temporal_features)
    print(f"   时序特征形状: {X_temporal.shape} (Users, 24)")

    # ================= 提取标签 (Labels) =================
    print("4. 提取人格标签 (Big Five)...")
    label_cols = ['sEXT', 'sNEU', 'sAGR', 'sCON', 'sOPN']
    y = df[label_cols].values
    print(f"   标签形状: {y.shape} (Users, 5)")

    # ================= 保存所有数据 =================
    data_bundle = {
        'X_text': X_text,       # (250, 384)
        'X_network': X_network, # (250, 4)
        'X_temporal': X_temporal,#(250, 24)
        'y': y,                 # (250, 5)
        'ids': df['AUTHID'].values # 保留ID以便后续查证
    }

    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(data_bundle, f)
    
    print(f"\n特征提取完成，所有数据已保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    extract_features()