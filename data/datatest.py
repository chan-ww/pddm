# import pickle
#
# # 指定pickle文件的路径
# pkl_file_path = '/home/xfast/CWW/CIKM2024/embeddings.pkl'
#
# # 从pickle文件中加载embeddings
# with open(pkl_file_path, 'rb') as file:
#     embeddings = pickle.load(file)
#
# # 假设你想获取ID为'N55528'的embedding
# key = 'N55528'
#
# # 检查key是否存在于embeddings中，然后获取embedding
# if key in embeddings:
#     embedding = embeddings[key]
#     print(embedding.max(), embedding.min(), embedding.mean())
#     print(f"找到ID为{key}的embedding。")
#     # 在这里可以对embedding进行进一步的处理或分析
# else:
#     print(f"未找到ID为{key}的embedding。")
import numpy as np
matrix_loaded = np.load('/home/xfast/CWW/matrix.npy')
print(matrix_loaded.shape)
