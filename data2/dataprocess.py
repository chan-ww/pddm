import pandas as pd

# 读取两个TSV文件，没有列名
new1 = pd.read_csv('news1.tsv', sep='\t', header=None)
new2 = pd.read_csv('news.tsv', sep='\t', header=None)

# 将第一列设置为ID
new1_id = new1[0]
new2_id = new2[0]

# 从new2中移除new1中已存在的行
new_diff = new2[~new2_id.isin(new1_id)]

# 将结果保存到一个新的TSV文件，没有列名
new_diff.to_csv('new_diff.tsv', sep='\t', index=False, header=False)

print('完成：new_diff.tsv 文件已创建。')
