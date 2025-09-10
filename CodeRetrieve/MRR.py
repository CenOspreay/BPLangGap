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

def prune_graph(graph, pruning_ratio=0.4):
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


device = torch.device('cuda:1')
vocablen = open_v('/saved_var/xlcost/vocablen.pkl')
model = models.GMNnet(vocablen, embedding_dim=100, num_layers=4, device=device).to(device)
model_path = './saved_model/temp-0.7/retrieval_epoch5.pt'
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

embeddings = {}  # (pid, lang) -> vector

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

            embeddings[(pid, lang_id)] = vec.detach().cpu()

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



# 对每个语言做一次 MRR
# all_mrrs = []
# for lang_id in lang_files:
#     # query set & candidate set
#     queries = [(pid, vec) for (pid, l, vec) in embeddings if l == lang_id]
#     cands = [(pid, vec) for (pid, l, vec) in embeddings if l != lang_id]
#
#     rrs = []
#     for pid, q_emb in tqdm(queries, desc=f"Retrieving lang {lang_id} ({len(queries)} queries)", ncols=80):
#         ranked = retrieve(q_emb, cands)
#         rr = 0.0
#         for cand_pid, _, rank in ranked:
#             if cand_pid == pid:
#                 rr = 1.0 / rank
#                 break
#         rrs.append(rr)
#     mrr = sum(rrs)/len(rrs)
#     print(f"Language {lang_id} → Others MRR: {mrr:.4f}")
#     all_mrrs.append(mrr)
#
# print(f"Overall Cross-Lingual MRR: {np.mean(all_mrrs):.4f}")

# 对每个语言做一次 MRR（Multi‐answer 版本）
all_mrrs = []
for lang_id in lang_files:
    # query set & candidate set
    queries = [
        (pid, vec)
        for (pid, lang), vec in embeddings.items()
        if lang == lang_id
    ]
    cands = [
        (pid, vec)
        for (pid, lang), vec in embeddings.items()
        if lang != lang_id
    ]

    per_query_mrr = []
    all_rankings = {}
    for pid_q, q_vec in tqdm(queries,
                            desc=f"Retrieving lang {lang_id} ({len(queries)} queries)",
                            ncols=80):
        ranked = retrieve(q_vec, cands)  # [(cand_pid, score, rank), …]

        top100 = ranked[:100]
        all_rankings[pid_q] = [
            {"pid": cand_pid, "score": score, "rank": rank}
            for cand_pid, score, rank in top100
        ]

        # 1) 收集所有正确答案的位置的 reciprocal rank
        query_rrs = []
        for cand_pid, _, rank in ranked[:100]:
            if cand_pid == pid_q:
                query_rrs.append(1.0 / rank)

        # 2) 计算这一条 query 的 MRR：
        #    如果一条都没有命中，就 0；否则就把所有 reciprocal rank 平均
        if query_rrs:
            per_query_mrr.append(round(np.mean(query_rrs), 4))
        else:
            per_query_mrr.append(0.0)

    with open(f"{lang_id}_all_rankings.json", "w", encoding="utf-8") as fout:
        json.dump(all_rankings, fout, ensure_ascii=False, indent=2)

    # 3) 本语言到其它语言的平均 MRR
    mrr = round(np.mean(per_query_mrr), 4)
    print(f"Language {lang_id} → Others MRR: {mrr:.4f}")
    all_mrrs.append(mrr)


print(f"Overall Cross-Lingual MRR: {np.mean(all_mrrs):.4f}")


# # 假设你的语言 ID 里，Python 对应 lang_id = 2
# PY_ID = 1
#
# # 1) 先筛出所有 Python 查询，再只取前 10
# py_queries = [(pid, vec)
#               for (pid, l, vec) in embeddings
#               if l == PY_ID]
#
# # 2) 候选集仍是其它所有语言
# cands = [(pid, vec)
#          for (pid, l, vec) in embeddings
#          if l != PY_ID]
#
# # 3) 对这 10 条依次检索
# for pid, q_emb in tqdm(py_queries, desc="Testing Python top-10", ncols=60):
#     ranked = retrieve(q_emb, cands)   # 返回 [(cand_pid, score, rank), …]
#
#     # 打印一下这条查询的前 10 个结果
#     print(f"\nQuery PID = {pid}")
#     for cand_pid, score, rank in ranked[:10]:
#         print(f"  Rank {rank:2d}  PID={cand_pid:<10s}  Score={score:.4f}")


# # # 各个语言对
# lang_ids = list(lang_files.keys())          # e.g. [1,2,3,4,5]
# n_lang = len(lang_ids)
#
# # 初始化存放 MRR 的矩阵
# mrr_matrix = np.zeros((n_lang, n_lang), dtype=float)
#
# # 对每对 (src_lang, tgt_lang) 计算 MRR
# for i, src in enumerate(lang_ids):
#     # 提取当前源语言的所有查询
#     queries = [
#                 (pid, vec)
#                 for (pid, lang), vec in embeddings.items()
#                 if lang == src
#             ]
#     for j, tgt in enumerate(lang_ids):
#         if src == tgt:
#             mrr_matrix[i, j] = np.nan   # 自身 → 自身可以设为 NaN
#             continue
#
#         # 提取当前目标语言的所有候选··
#         cands = [
#                 (pid, vec)
#                 for (pid, lang), vec in embeddings.items()
#                 if lang == tgt
#             ]
#
#         # 为每个查询计算 Reciprocal Rank
#         rrs = []
#         for pid_q, q_emb in tqdm(queries,
#                                  desc=f"Retrieving {src}→{tgt}",
#                                  leave=False):
#             ranked = retrieve(q_emb, cands)
#             # 找到第一个 pid 相同的 rank
#             rr = next((1.0/rank for pid2,_,rank in ranked if pid2 == pid_q), 0.0)
#             rrs.append(rr)
#
#         mrr = float(np.mean(rrs))
#         mrr_matrix[i, j] = mrr
#
# # 构造 DataFrame ，行/列都用语言 ID 或者你自己定义的名字
# lang_names = {1:'C', 2:'Python', 3:'C++', 4:'Java', 5:'C#'}
# df = pd.DataFrame(
#     mrr_matrix,
#     index=[lang_names[l] for l in lang_ids],
#     columns=[lang_names[l] for l in lang_ids]
# )
#
# print("\nCross-Language MRR (rows=source, cols=target):")
# print(df.round(4))

# c_id = 1
# mrr_to_C = {}
# lang_names = {1:'C', 2:'Python', 3:'C++', 4:'Java', 5:'C#'}
#
# for src in lang_ids:
#     if src == c_id:
#         continue
#
#     queries = [(pid, vec) for pid, lang, vec in embeddings if lang == src]
#     # 所有 C 语言的候选
#     cands = [(pid, vec) for pid, lang, vec in embeddings if lang == c_id]
#     tgt_pids = {pid for (pid, l, vec) in embeddings if l == c_id}
#     valid_queries = [(pid, vec) for (pid, vec) in queries if pid in tgt_pids]
#     rrs = []
#     for pid_q, q_emb in tqdm(valid_queries, desc=f"MRR: {lang_names[src]}→{lang_names[c_id]}"):
#         ranked = retrieve(q_emb, cands)
#         # 找到第一个 pid 相同的 rank
#         rr = next((1.0/rank for pid2,_,rank in ranked if pid2 == pid_q), 0.0)
#         rrs.append(rr)
#
#     mrr_to_C[src] = float(np.mean(rrs))
#
# df = pd.DataFrame.from_dict(
#     mrr_to_C,
#     orient='index',
#     columns=['MRR→C']
# )
# df.index = [lang_names[s] for s in df.index]
# print(df.round(4))
