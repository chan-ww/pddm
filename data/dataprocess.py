import csv
import json


def load_news_data_with_entities(filename='news.tsv'):
    news_data = {}
    with open(filename, 'r', encoding='utf-8') as file:
        reader = csv.reader(file, delimiter='\t')

        for row in reader:
            news_id = row[0]
            category = row[1]
            entities_data = row[6] if len(row) > 6 else '[]'  # 第七列，确保即使为空也不会出错

            # 尝试解析实体信息
            try:
                entities = json.loads(entities_data)
            except json.JSONDecodeError:
                entities = [category]


            # 提取实体的Label
            #entity_labels = [entity['Label'] for entity in entities]
                # 提取实体的Label，如果Label为空或不存在，则使用类别
            entity_labels = []
            for entity in entities:
                if isinstance(entity, str):
                    label=entity
                else:
                    label = entity.get('Label', '')
                if label:  # 如果label存在且不为空
                    entity_labels.append(label)
                else:  # 如果label为空或不存在
                    entity_labels.append(category)  # 使用类别作为实体

            # 如果经过上述处理后实体标签列表仍为空，则直接使用类别
            if not entity_labels:
                entity_labels = [category]

            description = row[4] if row[4] else row[3]  # 如果Description为空，则使用Title作为替代
            news_data[news_id] = {
                'Category': category ,
                'Subcategory': row[2],
                'Title': row[3],
                'Description': description,
                'URL': row[5],
                'Entities': entity_labels  # 使用提取的实体标签替换原始JSON字符串
            }
    return news_data


# 载入数据并提取实体标签
filename = 'news_diff.tsv'
news_data = load_news_data_with_entities(filename)



result_list=[]
prompt="Please provide detailed information about the following news event, including its background,associated information, main content, keywords, entities involved such as individuals or organizations, and related news information.Give the following news："
# 示例查询
entity=""
for news_id, news_info in news_data.items():
    print(f"News ID: {news_id}")
    print(f"Category: {news_info['Category']}")
    print(f"Subcategory: {news_info['Subcategory']}")
    print(f"Title: {news_info['Title']}")
    print(f"Description: {news_info['Description']}")
    print(f"URL: {news_info['URL']}")
    print(f"Entities: {', '.join(news_info['Entities'])}")
    print("---------------------------------------------------")
    for i in news_info['Entities']:
        entity=entity+i+" "
    json_file_path="/home/xfast/CWW/NewsQuery_diff.json"
    data = {
                "instruction": prompt,
                "ID":news_id,
                "input": prompt+news_info['Description'],
                "output": news_info['Category']+" "+news_info['Subcategory']+" "+entity+" c"+news_info['Description'],
                "history": ""
            }
            # 将结果添加到列表中
    result_list.append(data)
    entity = ""

with open(json_file_path, 'w', encoding="utf8") as json_file:
    json.dump(result_list, json_file, indent=2, ensure_ascii=False)

