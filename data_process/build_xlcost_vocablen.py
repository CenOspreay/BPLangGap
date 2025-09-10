import os
import json
import pickle
from collections import Counter
from tree_sitter import Language, Parser
import networkx as nx

# === 首先加载你的 Tree-sitter parser ===
Language.build_library(
    'build/my-languages.so',
    [
        'build/tree-sitter-c',
        'build/tree-sitter-cpp',
        'build/tree-sitter-java',
        'build/tree-sitter-python',
        'build/tree-sitter-c-sharp',
        'build/tree-sitter-php',
        'build/tree-sitter-javascript',
    ]
)
CPP = Language('build/my-languages.so', 'cpp')
CS  = Language('build/my-languages.so', 'c_sharp')
JAVA= Language('build/my-languages.so', 'java')
PY  = Language('build/my-languages.so', 'python')
C   = Language('build/my-languages.so', 'c')
PHP = Language('build/my-languages.so', 'php')
JS  = Language('build/my-languages.so', 'javascript')

def parse_code_to_graph(code, language_id):
    parser = Parser()
    if   language_id==1: parser.set_language(C)
    elif language_id==3: parser.set_language(CPP)
    elif language_id==4: parser.set_language(JAVA)
    elif language_id==2: parser.set_language(PY)
    else:                parser.set_language(CS)

    tree = parser.parse(code.encode('utf8'))
    root = tree.root_node
    G = nx.DiGraph()
    # 全局节点
    G.add_node("global_node", label="global")
    control = {'if_statement','for_statement','while_statement'}

    def dfs(node, parent=None):
        nid = id(node)
        G.add_node(nid, label=node.type)
        if parent is not None:
            G.add_edge(parent, nid)
        # 控制流边
        if node.type in control:
            G.add_edge("global_node", nid)
        for c in node.children:
            dfs(c, nid)

    dfs(root)
    return G

# === 五个语言文件列表 ===
lang_files = {
    1: "./saved_var/xlcost/train/c.jsonl",
    2: "./saved_var/xlcost/train/python.jsonl",
    3: "./saved_var/xlcost/train/c++.jsonl",
    4: "./saved_var/xlcost/train/java.jsonl",
    5: "./saved_var/xlcost/train/c#.jsonl",
}

# 统计所有节点类型的出现频次
label_counter = Counter()

for lang_id, path in lang_files.items():
    print(f">> 处理语言 {lang_id}，文件：{path}")
    with open(path, 'r', encoding='utf-8') as fin:
        for i, line in enumerate(fin):
            item = json.loads(line)
            code = item['code']
            G = parse_code_to_graph(code, lang_id)
            if G is None:
                continue
            for _, data in G.nodes(data=True):
                label_counter[data['label']] += 1

# 构建词表：节点类型 → id
vocab = {label: idx for idx, label in enumerate(label_counter.keys())}
vocab['<unk>'] = len(vocab)

# 保存
os.makedirs('./saved_var/xlcost/', exist_ok=True)
with open('./saved_var/xlcost/vocablen.pkl', 'wb') as f:
    pickle.dump(len(vocab), f)
with open('./saved_var/xlcost/vocab-dict.pkl', 'wb') as f:
    pickle.dump(vocab, f)

print(f"Done! 词表大小：{len(vocab)}，已保存到 saved_var/xlcost/")
