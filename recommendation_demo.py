import torch
import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from models import MultimodalFusion

# ================= 配置 =================
FEATURE_FILE = r'processed_features.pkl'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TOP_K = 3 # 推荐几个好友
# =======================================

def recommend_system():
    # 1. 准备数据和模型
    print("正在初始化推荐引擎...")
    with open(FEATURE_FILE, 'rb') as f:
        data = pickle.load(f)
    
    X_text = torch.FloatTensor(data['X_text']).to(DEVICE)
    X_net = torch.FloatTensor(data['X_network']).to(DEVICE)
    X_time = torch.FloatTensor(data['X_temporal']).to(DEVICE)
    user_ids = data['ids'] # 真实的用户ID
    
    # 2. 提取特征 
    model = MultimodalFusion().to(DEVICE)
    model.eval()
    
    with torch.no_grad():
        _, embeddings = model(X_text, X_net, X_time, return_features=True)
        embeddings = embeddings.cpu().numpy()
    
    print(f"特征库构建完成，包含 {len(user_ids)} 位用户。")
    
    # 3. 模拟推荐场景
    # 随机选一个用户作为目标
    target_idx = np.random.randint(0, len(user_ids))
    target_user_id = user_ids[target_idx]
    target_emb = embeddings[target_idx].reshape(1, -1)
    
    print(f"\n>>> 正在为用户 [{target_user_id}] 生成推荐...")
    
    # 计算与所有其他用户的相似度
    sim_scores = cosine_similarity(target_emb, embeddings)[0]
    
    # 排序 (从高到低)，排除自己
    sorted_indices = np.argsort(sim_scores)[::-1]
    recommendations = [i for i in sorted_indices if i != target_idx][:TOP_K]
    
    # 4. 输出结果
    print("\n推荐列表 (基于多模态相似度):")
    for rank, idx in enumerate(recommendations):
        sim = sim_scores[idx]
        uid = user_ids[idx]
        print(f"   TOP {rank+1}: 用户 {uid} (相似度: {sim:.4f})")
        
        # 简单解释一下为什么推荐
        # 比如打印一下他们是否在同一个时间段活跃 (简单的解释性)
        target_hour = np.argmax(data['X_temporal'][target_idx])
        rec_hour = np.argmax(data['X_temporal'][idx])
        if target_hour == rec_hour:
            print(f"      -> 理由: 你们通常都在 {target_hour}点 左右活跃！")

if __name__ == "__main__":
    recommend_system()