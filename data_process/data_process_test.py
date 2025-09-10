import random

# === 加载 vocab_dict 替代 hash(label) ===
import pickle
vocab_dict_path = '../saved_var/new_test/vocblen-mix-400-graph_mode-more_data-10-1-pruning-less-0.4-full-dict.pkl'
with open(vocab_dict_path, 'rb') as f:
    vocab_dict = pickle.load(f)


from tree_sitter import Language, Parser
import networkx as nx
import json
import os
import pickle

# 加载 Tree-sitter 解析器
Language.build_library(
    '../build/my-languages.so',
    [
        '../build/tree-sitter-c',
        '../build/tree-sitter-cpp',
        '../build/tree-sitter-java',
        '../build/tree-sitter-python',
        '../build/tree-sitter-c-sharp',
        '../build/tree-sitter-php',
        '../build/tree-sitter-javascript'
    ]
)

CPP_LANGUAGE = Language('../build/my-languages.so', 'cpp')
CS_LANGUAGE = Language('../build/my-languages.so', 'c_sharp')
JAVA_LANGUAGE = Language('../build/my-languages.so', 'java')
PYTHON_LANGUAGE = Language('../build/my-languages.so', 'python')
C_LANGUAGE = Language('../build/my-languages.so', 'c')
PHP_LANGUAGE = Language('../build/my-languages.so', 'php')
JS_LANGUAGE = Language('../build/my-languages.so', 'javascript')


language_dict = {"java": 4, "py": 2, "c": 1, "cpp": 3, "cs": 5}


# 定义 Example 类
class Example(object):
    """A single training/test example."""

    def __init__(self, source1, source2, target, lang1, lang2):
        self.source = [source1, source2]
        self.lang = [lang1, lang2]
        self.target = target


# 获取类别 ID 的函数
def get_category_id(category):
    return language_dict.setdefault(category, len(language_dict) + 1)


# 读取示例数据
def read_examples(filename):
    examples = []
    with open(filename, encoding="utf-8") as f:
        for line in f:
            js = json.loads(line.strip())
            examples.append(Example(
                source1=js['Code1'].strip(),
                source2=js['Code2'].strip(),
                target=' '.join(str(js['Task']).replace('-', ' ').split()),
                lang1=get_category_id(js['Category1']),
                lang2=get_category_id(js['Category2']),
            ))
    return examples


# 解析代码生成 AST 并转换为图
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
        # global_node_id = "global_node"
        # graph.add_node(global_node_id, label="global")
        #
        # control_node_types = {'if_statement', 'for_statement', 'while_statement'}

        def traverse_tree(node, parent_id=None):
            node_id = id(node)
            graph.add_node(node_id, label=node.type)

            # 父子连接
            if parent_id is not None:
                graph.add_edge(parent_id, node_id)

            # # 如果是控制结构节点，连接到 global node
            # if node.type in control_node_types:
            #     graph.add_edge(global_node_id, node_id)
            #
            #     # 特别添加 control-flow 边（语义连接）
            #     if node.type == 'if_statement':
            #         # 通常第一个 child 是 condition，后面是 consequence / alternate
            #         if len(node.children) >= 2:
            #             graph.add_edge(node_id, id(node.children[1]))  # consequence
            #         if len(node.children) >= 3:
            #             graph.add_edge(node_id, id(node.children[2]))  # alternate (if exists)
            #
            #     elif node.type in {'for_statement', 'while_statement'}:
            #         # 通常最后一个是 body
            #         if len(node.children) >= 1:
            #             graph.add_edge(node_id, id(node.children[-1]))  # loop body

            for child in node.children:
                traverse_tree(child, node_id)

        traverse_tree(root)
        return graph

    except Exception as e:
        print(f"Error parsing code: {e}")
        return None



# 剪枝图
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



# 处理数据集并保存到文件
def process_dataset(filename, output_dir='../saved_var/new_test'):
    data_examples = read_examples(filename)
    random.shuffle(data_examples)
    os.makedirs(output_dir, exist_ok=True)
    all_data = []
    batch_size = 24
    batch_group = []

    for i, example in enumerate(data_examples):
        print(f"Processing example {i}...")
        code1_graph = parse_code_to_graph(example.source[0], example.lang[0])
        code2_graph = parse_code_to_graph(example.source[1], example.lang[1])
        if code1_graph is None or code2_graph is None:
            continue
        pruned_graph1 = prune_graph(code1_graph)
        pruned_graph2 = prune_graph(code2_graph)

        def graph_to_data(graph):
            nodes = list(graph.nodes)
            node_index = {node: idx for idx, node in enumerate(nodes)}
            edge_index_src = []
            edge_index_dst = []
            edge_attr = []
            for src, dst in graph.edges:
                edge_index_src.append(node_index[src])
                edge_index_dst.append(node_index[dst])
                edge_attr.append([0])
            x = [[vocab_dict.get(graph.nodes[node]['label'], vocab_dict['<unk>'])] for node in nodes]
            return x, [edge_index_src, edge_index_dst], edge_attr

        x1, edge_index1, edge_attr1 = graph_to_data(pruned_graph1)
        x2, edge_index2, edge_attr2 = graph_to_data(pruned_graph2)
        custom_data = [[x1, x2, edge_index1, edge_index2, edge_attr1, edge_attr2], 1, example.target]
        batch_group.append(custom_data)

        if len(batch_group) == batch_size:
            all_data.append(batch_group)
            batch_group = []

    if batch_group:
        all_data.append(batch_group)

    output_filename = f"test_iter-mix-400-graph_mode-no_process-10-1-pruning-less-0-full"
    output_path = os.path.join(output_dir, output_filename)
    with open(output_path, 'wb') as f:
        pickle.dump(all_data, f)
    print(f"Saved processed data to {output_path}")


if __name__ == "__main__":
    process_dataset('../jsondata/pair_test.jsonl')