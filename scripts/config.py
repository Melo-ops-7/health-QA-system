# -*- coding: utf-8 -*-
"""项目配置文件：数据路径 + Neo4j 连接参数。"""

import os

# 医疗数据文件路径（指向 data/medical.json）
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDICAL_DATA_PATH = os.path.join(BASE_DIR, "data", "medical.json")

# Neo4j 连接参数
# medical.py 里是 GraphDatabase.driver(**NEO4J_CONFIG)，
# 所以这里必须是字典，键名对应 driver() 的参数：uri 和 auth
NEO4J_CONFIG = {
    "uri": "neo4j://localhost:7687",  # 如果你的 Neo4j 在本机，一般不用改
    "auth": ("neo4j", "1234567890"),  # 改成你自己的用户名和密码
    "database": "djk"  # Neo4j 4.x 及以上版本需要指定数据库名，默认是 neo4j
}
