import pickle
from collections import Counter
from data_process.data_process_train import read_examples, parse_code_to_graph


def build_vocablen(filename, save_path):
    examples = read_examples(filename)
    label_counter = Counter()

    for i, example in enumerate(examples):
        print(f"Parsing example {i}")
        for source, lang in zip(example.source, example.lang):
            g = parse_code_to_graph(source, lang)
            if g is not None:
                for node in g.nodes:
                    label = g.nodes[node]['label']
                    label_counter[label] += 1

    vocab = {label: idx for idx, label in enumerate(label_counter)}
    vocab['<unk>'] = len(vocab)
    with open(save_path, 'wb') as f:
        pickle.dump(len(vocab), f)

    # 保存 vocab 词典
    with open(save_path + '-dict.pkl', 'wb') as f:
        pickle.dump(vocab, f)
    print(f"Vocab size = {len(vocab)} saved to {save_path}")


if __name__ == "__main__":
    json_path = '../jsondata/pair_train.jsonl'
    save_path = '../saved_var/new_test/vocblen-mix-400-graph_mode-more_data-10-1-pruning-less-0.4-full'
    build_vocablen(json_path, save_path)
