import json
import os

def detokenize(code_tokens, indent_str="    "):
    """
    将 code_tokens 列表拼接成源码字符串，
    处理 NEW_LINE、INDENT、DEDENT 并还原缩进。
    """
    parts = []
    indent_level = 0
    need_indent = False

    for tk in code_tokens:
        if tk == "NEW_LINE":
            parts.append("\n")
            need_indent = True
        elif tk == "INDENT":
            indent_level += 1
        elif tk == "DEDENT":
            indent_level = max(indent_level - 1, 0)
        else:
            if need_indent:
                parts.append(indent_str * indent_level)
                need_indent = False
            parts.append(tk + " ")
    code = "".join(parts)
    # 清理多余空格
    return "\n".join(line.rstrip() for line in code.splitlines())

# 读取原始 JSONL，生成 detokenized 代码列表
detokenized = []
input_path = './XLcost_data/XLCoST_data/retrieval/code2code_search/program_level/C#/train.jsonl'
with open(input_path, 'r', encoding='utf-8') as fin:
    for line in fin:
        item = json.loads(line)
        # 使用 code_tokens 而非 docstring_tokens
        code_str = detokenize(item.get('docstring_tokens', []))
        detokenized.append({
            'url': item.get('url'),
            'code': code_str
        })

# 将结果写入新的 JSONL 文件
output_path = './saved_var/xlcost/train/c#.jsonl'
# 确保目录存在
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, 'w', encoding='utf-8') as fout:
    for entry in detokenized:
        fout.write(json.dumps(entry, ensure_ascii=False) + '\n')

print(f"已生成 detokenized 代码文件：{output_path}，共包含 {len(detokenized)} 条记录。")
