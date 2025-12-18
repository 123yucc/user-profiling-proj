import pandas as pd
import numpy as np
import os

DATA_PATH = r'proj/dataset/mypersonality_final.csv' 

def load_and_preprocess_data(file_path):
    print(f"正在加载数据: {file_path} ...")
    
    df = None
    
    # 尝试不同的编码方式读取
    encodings_to_try = ['cp1252', 'latin1', 'utf-8']
    
    for encoding in encodings_to_try:
        try:
            print(f"尝试使用 {encoding} 编码读取...")
            # Pandas 1.3+ / 2.0+ 使用 on_bad_lines='skip'
            # 这里的 engine='python' 有时能更灵活地处理特殊字符
            df = pd.read_csv(
                file_path, 
                encoding=encoding, 
                on_bad_lines='skip'  # 替换了旧版的 error_bad_lines
            )
            print(f"成功使用 {encoding} 读取！")
            break
        except TypeError:
            # 这里做一个向后兼容的尝试（极少情况会走到这里）
            try:
                df = pd.read_csv(file_path, encoding=encoding, error_bad_lines=False)
                break
            except Exception:
                continue
        except UnicodeDecodeError:
            print(f"{encoding} 解码失败，尝试下一个...")
            continue
        except FileNotFoundError:
            print(f"错误：找不到文件 {file_path}")
            return None
        except Exception as e:
            print(f"读取发生未知错误: {e}")
            continue

    if df is None:
        print("无法读取文件，请检查路径或文件格式。")
        return None

    # 2. 重命名列 (去除空格和井号)
    df.columns = [c.strip().replace('#', '') for c in df.columns]
    
    # 3. 转换日期格式
    df['DATE'] = pd.to_datetime(df['DATE'], errors='coerce')
    
    print(f"原始数据行数: {len(df)}")
    
    # 4. 按用户聚合 (Group by AUTHID)
    agg_rules = {
        'STATUS': list,          # 文本列表
        'DATE': list,            # 时间列表
        # 标签 (取第一条)
        'sEXT': 'first', 'sNEU': 'first', 'sAGR': 'first', 'sCON': 'first', 'sOPN': 'first',
        # 网络特征 (取第一条)
        'NETWORKSIZE': 'first', 'BETWEENNESS': 'first', 'DENSITY': 'first', 'TRANSITIVITY': 'first'
    }
    
    # 检查列名是否存在，防止KeyError（有些版本的csv列名可能略有不同）
    available_cols = df.columns.tolist()
    final_agg_rules = {k: v for k, v in agg_rules.items() if k in available_cols}
    
    # 执行聚合
    if 'AUTHID' in df.columns:
        user_df = df.groupby('AUTHID').agg(final_agg_rules).reset_index()
        print(f"聚合后用户数: {len(user_df)}")
        return user_df
    else:
        print("错误：CSV中未找到 'AUTHID' 列，请检查列名。")
        print("当前列名:", df.columns)
        return None

if __name__ == "__main__":
    if os.path.exists(DATA_PATH):
        df_users = load_and_preprocess_data(DATA_PATH)
        if df_users is not None:
            print("\n数据预览 (Top 3):")
            print(df_users.head(3))
            print(f"\n测试成功！第一个用户的状态数量: {len(df_users.iloc[0]['STATUS'])}")
    else:
        print(f"错误：文件不存在 -> {os.path.abspath(DATA_PATH)}")