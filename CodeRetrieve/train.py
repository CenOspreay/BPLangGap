import pickle
import random
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn import DataParallel
from tqdm import tqdm

from models import GMNnet  # 只需要你的模型定义

# —— 1. 加载已经处理好的图数据列表 ——
# 每个 item 是个 dict: { 'x':[[...]], 'edge_index':[[...],[...]], 'edge_attr':[[...]],
#                           'pid': '9359', 'lang': 2 }
with open('./saved_var/xlcost/train/xlcost_graph_dataset.pkl','rb') as f:


    examples = pickle.load(f)
print("Loaded examples:", len(examples))

# —— 2. 建 pid -> idx 列表的映射，用于采正例 ——
pid2idx = defaultdict(list)
for idx, ex in enumerate(examples):
    pid2idx[ex['pid']].append(idx)

# —— 3. Dataset 只负责——给定一个索引，产出 query 图 ＋ 一组 candidate 图 ＋ label vector ——
class RetrievalDataset(Dataset):
    def __init__(self, examples, pid2idx, neg_k):
        self.examples = examples
        self.pid2idx  = pid2idx
        self.neg_k    = neg_k

        # 只保留那些 pid 在 examples 里出现 ≥2 次的样本索引
        self.valid_idxs = [
            i for i, ex in enumerate(examples)
            if len(self.pid2idx[ex['pid']]) > 1
        ]
        print(f"Filtered {len(examples)} → {len(self.valid_idxs)} valid queries")

    def __len__(self):
        # Dataset 长度变成过滤后的数量
        return len(self.valid_idxs)

    def __getitem__(self, idx):
        # 先把 idx 映射回原 examples 的位置
        real_i = self.valid_idxs[idx]
        ex_q   = self.examples[real_i]
        pid_q  = ex_q['pid']

        # 1) Query 图
        xq, (src_q,dst_q), eaq = ex_q['x'], ex_q['edge_index'], ex_q['edge_attr']

        # 2) 挑一个正例（此时一定存在）
        pos_choices = [j for j in self.pid2idx[pid_q] if j != real_i]
        pos_j = random.choice(pos_choices)

        # 3) 随机挑 neg_k 个负例
        all_other = [i for i in range(len(self.examples))
                     if self.examples[i]['pid'] != pid_q]
        neg_js = random.sample(all_other, self.neg_k)

        # 4) 合并正负
        cand_js = [pos_j] + neg_js
        label   = 0   # cross_entropy 里永远把正例放在第 0 位

        cand_x, cand_ei, cand_ea = [], [], []
        for j in cand_js:
            ex = self.examples[j]
            cand_x.append(ex['x'])
            cand_ei.append(ex['edge_index'])
            cand_ea.append(ex['edge_attr'])

        return (xq, src_q, dst_q, eaq), (cand_x, cand_ei, cand_ea), label


def collate_fn(batch):
    queries, all_cands, labels = zip(*batch)
    # labels 现在是一个 tuple of ints
    labels = torch.tensor(labels, dtype=torch.long)   # shape [B]
    return queries, all_cands, labels

# —— 4. DataLoader ——
dataset = RetrievalDataset(examples, pid2idx, neg_k=10)
loader  = DataLoader(dataset, batch_size=8,
                     shuffle=True, collate_fn=collate_fn)

# —— 5. 模型 + 优化器 ——
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
with open('./saved_var/xlcost/vocablen.pkl','rb') as f:
    vocab_len = pickle.load(f)

model = GMNnet(vocab_len, embedding_dim=100, num_layers=4, device=device)
model = DataParallel(model, device_ids=[0,1]).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# —— 6. 训练循环 ——
for epoch in range(1, 6):
    model.train()
    total_loss = 0.0
    for queries, all_cands, labels in tqdm(loader, desc=f"Epoch {epoch}"):
        optimizer.zero_grad()

        B = len(queries)
        q_embs, cand_embs = [], []

        # 6.1) 逐条编码（也可以批量化优化）
        for i in range(B):
            xq, src_q, dst_q, eaq = queries[i]
            xq = torch.tensor(xq, dtype=torch.long, device=device)
            eiq = torch.tensor([src_q, dst_q], dtype=torch.long, device=device)
            eaq = torch.tensor(eaq, dtype=torch.long, device=device)
            data1 = [xq, xq, eiq, eiq, eaq, eaq]
            h1, *_ = model.module.forward(data1)
            q_embs.append(h1.squeeze(0))

            xs, eis, eas = all_cands[i]
            emb_list = []
            for xj, (src_j, dst_j), eaj in zip(xs, eis, eas):
                xj  = torch.tensor(xj,  dtype=torch.long, device=device)
                eij = torch.tensor([src_j,dst_j], dtype=torch.long, device=device)
                eaj = torch.tensor(eaj, dtype=torch.long, device=device)
                data2 = [xj, xj, eij, eij, eaj, eaj]
                h2, *_ = model.module.forward(data2)
                emb_list.append(h2.squeeze(0))
            cand_embs.append(torch.stack(emb_list, dim=0))  # [Ncand, D]

        # 6.2) 组织成矩阵做 InfoNCE
        Q = torch.stack(q_embs, dim=0)             # [B, D]
        C = torch.stack(cand_embs, dim=0)          # [B, Ncand, D]
        sims = torch.bmm(Q.unsqueeze(1), C.transpose(1,2)).squeeze(1)  # [B, Ncand]

        loss = F.cross_entropy(sims/0.7, labels.to(device))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch} avg loss: {total_loss/len(loader):.4f}")
    torch.save(model.state_dict(), f'./saved_model/temp-0.7/retrieval_epoch{epoch}.pt')
