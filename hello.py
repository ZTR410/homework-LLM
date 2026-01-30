import pickle
import os

def read_pkl_file(file_path):
    """
    读取PKL文件
    
    参数:
        file_path: PKL文件路径
        
    返回:
        文件内容
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 检查文件扩展名
        if not file_path.lower().endswith('.pkl'):
            print(f"警告: 文件扩展名不是.pkl: {file_path}")
        
        # 以二进制模式读取文件
        with open(file_path, 'rb') as file:
            data = pickle.load(file)
        
        print(f"成功读取PKL文件: {file_path}")
        return data
    
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return None
    except pickle.UnpicklingError as e:
        print(f"错误: 无法解析PKL文件 - {e}")
        return None
    except Exception as e:
        print(f"错误: 读取文件时发生意外错误 - {e}")
        return None

# 使用示例
if __name__ == "__main__":
    # 指定你的PKL文件路径
    pkl_file_path = "data\d42_test_bostonbombings_vec.pkl"  # 请替换为实际文件路径
    
    # 读取PKL文件
    data = read_pkl_file(pkl_file_path)
    
    if data is not None:
        print("\n文件内容类型:", type(data))
        print("文件内容:")
        print(data)
        
        # 根据数据类型进行进一步处理
        if isinstance(data, dict):
            print(f"\n字典键: {list(data.keys())}")
            print(f"字典长度: {len(data)}")
        elif isinstance(data, list):
            print(f"\n列表长度: {len(data)}")
        elif isinstance(data, (str, int, float, bool)):
            print(f"\n简单数据类型: {data}")