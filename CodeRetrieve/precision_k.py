import random
import pickle
import sys

import numpy as np
import torch
import torch.nn.functional as F
from tree_sitter import Language, Parser
import networkx as nx
import json
import os
from tqdm import tqdm
from collections import OrderedDict

import models
from CodeClone.Utils import open_v
from CodeClone.args import get_options
import pandas as pd


options = get_options()

# === 加载 vocab_dict 替代 hash(label) ===
vocab_dict_path = './saved_var/xlcost/vocab-dict.pkl'
with open(vocab_dict_path, 'rb') as f:
    vocab_dict = pickle.load(f)

# === 加载 Tree-sitter 解析器（保持不变） ===
Language.build_library(
    'build/my-languages.so',
    [
        'build/tree-sitter-c',
        'build/tree-sitter-cpp',
        'build/tree-sitter-java',
        'build/tree-sitter-python',
        'build/tree-sitter-c-sharp',
        'build/tree-sitter-php',
        'build/tree-sitter-javascript'
    ]
)
CPP_LANGUAGE = Language('build/my-languages.so', 'cpp')
CS_LANGUAGE = Language('build/my-languages.so', 'c_sharp')
JAVA_LANGUAGE = Language('build/my-languages.so', 'java')
PYTHON_LANGUAGE = Language('build/my-languages.so', 'python')
C_LANGUAGE = Language('build/my-languages.so', 'c')
PHP_LANGUAGE = Language('build/my-languages.so', 'php')
JS_LANGUAGE = Language('build/my-languages.so', 'javascript')

def parse_code_to_graph(code, language_id):
    try:
        parser = Parser()
        if language_id == 1:
            parser.set_language(C_LANGUAGE)
        elif language_id == 3:
            parser.set_language(CPP_LANGUAGE)
        elif language_id == 4:
            parser.set_language(JAVA_LANGUAGE)
        elif language_id == 2:
            parser.set_language(PYTHON_LANGUAGE)
        else:
            parser.set_language(CS_LANGUAGE)

        tree = parser.parse(bytes(code, "utf8"))
        root = tree.root_node
        graph = nx.DiGraph()

        # 添加 global node
        global_node_id = "global_node"
        graph.add_node(global_node_id, label="global")

        control_node_types = {'if_statement', 'for_statement', 'while_statement'}

        def traverse_tree(node, parent_id=None):
            node_id = id(node)
            graph.add_node(node_id, label=node.type)

            # 父子连接
            if parent_id is not None:
                graph.add_edge(parent_id, node_id)

            # 如果是控制结构节点，连接到 global node
            if node.type in control_node_types:
                graph.add_edge(global_node_id, node_id)

                # 特别添加 control-flow 边（语义连接）
                if node.type == 'if_statement':
                    # 通常第一个 child 是 condition，后面是 consequence / alternate
                    if len(node.children) >= 2:
                        graph.add_edge(node_id, id(node.children[1]))  # consequence
                    if len(node.children) >= 3:
                        graph.add_edge(node_id, id(node.children[2]))  # alternate (if exists)

                elif node.type in {'for_statement', 'while_statement'}:
                    # 通常最后一个是 body
                    if len(node.children) >= 1:
                        graph.add_edge(node_id, id(node.children[-1]))  # loop body

            for child in node.children:
                traverse_tree(child, node_id)

        traverse_tree(root)
        return graph

    except Exception as e:
        print(f"Error parsing code: {e}")
        return None

def prune_graph(graph, pruning_ratio=0):
    pruned_graph = graph.copy()
    protected_edges = set()

    control_node_types = {'if_statement', 'for_statement', 'while_statement'}

    for node in pruned_graph.nodes:
        label = pruned_graph.nodes[node]['label']

        # 保护 global_node 的所有边
        if node == "global_node":
            protected_edges.update(pruned_graph.edges(node))
            continue

        # 保护控制结构节点的所有出边（包括语义边）
        if label in control_node_types:
            protected_edges.update(pruned_graph.edges(node))

    # 计算可移除边集
    removable_edges = set(pruned_graph.edges) - protected_edges
    num_edges_to_remove = int(len(removable_edges) * pruning_ratio)

    # 随机移除非关键边
    removable_edges = list(removable_edges)
    random.shuffle(removable_edges)
    for edge in removable_edges[:num_edges_to_remove]:
        pruned_graph.remove_edge(*edge)

    return pruned_graph

# ===== 提取核心处理逻辑，支持传入任意示例列表 =====
def graph_to_data(graph):
    nodes = list(graph.nodes)
    idx_map = {n:i for i,n in enumerate(nodes)}
    src, dst, attr = [], [], []
    for u, v in graph.edges:
        src.append(idx_map[u])
        dst.append(idx_map[v])
        attr.append([0])
    x = [[vocab_dict.get(graph.nodes[n]['label'], vocab_dict['<unk>'])] for n in nodes]
    return x, [src, dst], attr

device = torch.device('cuda:0')
vocablen = open_v('/saved_var/xlcost/vocablen.pkl')
model = models.GMNnet(vocablen, embedding_dim=100, num_layers=4, device=device).to(device)
model_path = './saved_model/negk_1/retrieval_epoch1.pt'
raw_state = torch.load(model_path, map_location=device)
new_state = OrderedDict()
for k, v in raw_state.items():
    new_key = k.replace("module.", "")   # 去掉 DataParallel 的前缀
    new_state[new_key] = v

model.load_state_dict(new_state)
model.eval()


lang_files = {
    1: "./saved_var/xlcost/test/c.jsonl",
    2: "./saved_var/xlcost/test/python.jsonl",
    3: "./saved_var/xlcost/test/c++.jsonl",
    4: "./saved_var/xlcost/test/java.jsonl",
    5: "./saved_var/xlcost/test/c#.jsonl",
}

embeddings = []  # (pid, lang) -> vector

for lang_id, path in lang_files.items():
    print(f"\n>>> 开始处理语言 {lang_id}，文件：{path}")
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            item = json.loads(line)
            full_url = item["url"]  # e.g. "9359-Python/9359-C"
            left, _ = full_url.split("/")  # left = "9359-Python"
            pid = left.split("-")[0]
            code = item["code"]
            G = parse_code_to_graph(code, lang_id)
            G = prune_graph(G, 0)
            x, edge_index, edge_attr = graph_to_data(G)
            x = torch.tensor(x, dtype=torch.long, device=device)
            edge_index = torch.tensor(edge_index, dtype=torch.long, device=device)
            if edge_attr is not None:
                edge_attr = torch.tensor(edge_attr, dtype=torch.long, device=device)

            with torch.no_grad():
                vec = model.encode(x, edge_index, edge_attr)

            embeddings.append((pid, lang_id, vec))

# print(len(embeddings))


# —— 4. 检索函数 & MRR 计算 ——
def retrieve(q_vec, candidates):
    sims = []
    for pid2, emb2 in candidates:
        # emb2: Tensor [D]，q_vec: Tensor [D]
        score = F.cosine_similarity(q_vec.unsqueeze(0), emb2.unsqueeze(0), dim=1).item()
        sims.append((pid2, score))
    # 排序
    sims.sort(key=lambda x: x[1], reverse=True)
    # 打上 rank
    results = [(pid2, score, rank+1) for rank, (pid2,score) in enumerate(sims)]
    # print(results[:10])
    return results


lang_ids = list(lang_files.keys())          # e.g. [1,2,3,4,5]
n_lang = len(lang_ids)
lang_names = {1:'C', 2:'Python', 3:'C++', 4:'Java', 5:'C#'}

# K = 10
# n = len(lang_ids)
# precision_matrix = np.zeros((n, n), dtype=float)
#
# for i, src in enumerate(lang_ids):
#     # 拿出所有源语言为 src 的查询
#     queries = [(pid, vec) for pid, lang, vec in embeddings if lang == src]
#     for j, tgt in enumerate(lang_ids):
#         if src == tgt:
#             precision_matrix[i, j] = np.nan
#             continue
#
#         # 拿出所有目标语言为 tgt 的候选
#         cands = [(pid, vec) for pid, lang, vec in embeddings if lang == tgt]
#
#         hits = []
#         for pid_q, q_vec in tqdm(queries, desc=f"Precision@{K}: {lang_names[src]}→{lang_names[tgt]}"):
#             ranked = retrieve(q_vec, cands)
#             ranked_pids = [item[0] for item in ranked]
#
#             topk = ranked_pids[:K]
#             hit = 1.0 if pid_q in topk else 0.0
#             hits.append(hit)
#
#         precision_matrix[i, j] = np.mean(hits)
#
# # 构造 DataFrame 并打印
# idx = [lang_names[l] for l in lang_ids]
# cols = idx
# df_p = pd.DataFrame(precision_matrix, index=idx, columns=cols)
#
# print(f"\nPrecision@{K} 矩阵（行=源语言，列=目标语言）：")
# print(df_p.round(4))


K_list = [4]

for K in K_list:
    print(f"\n=== Precision@{K} ===")
    precision_all = []
    for src in lang_ids:
        # 1) 准备 query set 和 candidate set
        queries = [(pid, vec) for pid, lang, vec in embeddings if lang == src]
        cands   = [(pid, vec) for pid, lang, vec in embeddings if lang != src]

        precisions = []
        pbar = tqdm(queries,
                    desc=f"Precision@{K}: {lang_names[src]} → Others",
                    ncols=80, leave=False)
        for pid_q, q_vec in pbar:
            ranked = retrieve(q_vec, cands)             # [(pid, score, rank), …]
            topk = [pid for pid,_,_ in ranked[:K]]    # 取前 K 个 pid

            # 计算 topK 中有多少条 pid == pid_q
            correct_count = sum(1 for p in topk if p == pid_q)
            precisions.append(correct_count / K)

        avg_p = np.mean(precisions)
        print(f"  {lang_names[src]:<6} → Others = {avg_p:.4f}")
        precision_all.append(avg_p)

    overall = np.mean(precision_all)
    print(f"Overall Cross-Lingual Precision@{K}: {overall:.4f}")
