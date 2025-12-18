import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial'] 
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

def plot_performance_comparison():
    """
    图1：模型性能对比 (含 Fuzzy+GA)
    """
    # 数据录入
    data = {
        'Method': ['E1: Text', 'E2: Network', 'E3: Text+Net', 'E4: Full', 'E5: Fuzzy+GA'],
        'MAE': [0.6010, 0.5949, 0.5909, 0.5897, 0.5688],
        'Std': [0.0410, 0.0385, 0.0392, 0.0421, 0.0235] 
    }
    df = pd.DataFrame(data)

    plt.figure(figsize=(10, 6))
    # 绘制柱状图
    bars = plt.bar(df['Method'], df['MAE'], yerr=df['Std'], capsize=5, 
                   color=['#d9d9d9', '#d9d9d9', '#d9d9d9', '#9ecae1', '#3182bd'], # 突出最后两个
                   alpha=0.9, width=0.6)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                 f'{height:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.ylim(0.50, 0.65) # 调整Y轴范围，让差异更明显
    plt.ylabel('Mean Absolute Error (MAE)', fontsize=12)
    plt.title('各实验组性能对比', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('performance_comparison_final.png', dpi=300)
    print("生成图表: performance_comparison_final.png")

def plot_ga_weights_analysis():
    """
    图2：GA 权重适应性分布 
    """
    # 真实实验数据
    folds = ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5']
    weights = {
        'Text':    [0.02, 0.29, 0.02, 0.03, 0.57],
        'Network': [0.60, 0.21, 0.63, 0.38, 0.40],
        'Time':    [0.38, 0.51, 0.35, 0.59, 0.03]
    }
    
    df = pd.DataFrame(weights, index=folds)
    
    # 绘制堆叠柱状图
    ax = df.plot(kind='bar', stacked=True, figsize=(10, 6), 
                 color=['#ff9999', '#66b3ff', '#99ff99'], width=0.6)
    
    # 添加数值标签
    for c in ax.containers:
        ax.bar_label(c, fmt='%.2f', label_type='center', fontsize=10)
    
    plt.title('遗传算法在不同验证折(Fold)中的自适应权重分布', fontsize=14)
    plt.ylabel('Weight Contribution', fontsize=12)
    plt.xlabel('Cross-Validation Folds', fontsize=12)
    plt.legend(title='Modality', loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig('ga_weights_distribution.png', dpi=300)
    print("生成图表: ga_weights_distribution.png")



if __name__ == "__main__":
    plot_performance_comparison()
    plot_ga_weights_analysis()