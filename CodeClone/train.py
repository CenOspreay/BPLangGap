import sys

import models

print(sys.path[0])
from Utils import open_v, test
from tqdm import tqdm, trange
from args import get_options

options = get_options()
import logging

logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                    datefmt='%m/%d/%Y %H:%M:%S',
                    level=logging.INFO)
logger = logging.getLogger(__name__)
fh = logging.FileHandler(sys.path[0] + '\log\{}.log'.format(options.mode))
formats = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formats)
logger.addHandler(fh)

print(options.cuda)
logger.info(options)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim as optim

device = torch.device('cuda:0')

data_path = 'jsondata/pair_train.jsonl'
logger.info("Path:%s",data_path)

model_path = '../saved_model/mix-no_attn_hard_4_2_graph_mode_without-sib-next-pruning-less-con_loss_only-0.4-x.pt'

logger.info("Model Path:%s",model_path)
train_iter = open_v('../saved_var/new_test/train_iter-mix-400-graph_mode-more_data-10-1-pruning-less-0.4-full')
vocablen = open_v('../saved_var/new_test/vocblen-mix-{}-{}-{}-{}-{}-pruning-less-0.4-full'.format(options.maxtree,options.parse_mode,options.data_mode,options.aug_para,options.aug_multiply))
# vocablen = 42952
print(vocablen)
eval_iter = open_v('../saved_var/new_test/eval_iter-mix-400-graph_mode-more_data-10-1-pruning-less-0.4-full')

logger.info("***** Running model initialization *****")
import models

num_layers = int(options.num_layers)
model = models.GMNnet(vocablen, embedding_dim=100, num_layers=num_layers, device=device).to(device)
total_num = sum(p.numel() for p in model.parameters())
trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('Total Parameters:' + str(total_num))
print('Trainable Parameters' + str(trainable_num))

if options.train_mode:
    optimizer = optim.Adam(model.parameters(), lr=options.lr)
    criterion = nn.CosineEmbeddingLoss()
    criterion2 = nn.MSELoss()
    model.train()
    logger.info("***** Running model training *****")

    tau = 10
    temp_best_F1 = 0
    epochs = trange(options.num_epochs, leave=True, desc="Epoch")
    for epoch in epochs:
        totalloss = 0.0
        main_index = 0.0
        for index, batch in tqdm(enumerate(train_iter), total=len(train_iter), desc="Batches"):
            optimizer.zero_grad()
            posloss = 0
            graph_group_1 = []
            graph_group_2 = []
            taskid_list = []
            for data, label, taskid in batch:
                label = torch.tensor(1, dtype=torch.float, device=device)
                labelneg = torch.tensor(-1, dtype=torch.float, device=device)
                taskid_list.append(taskid)
                x1, x2, edge_index1, edge_index2, edge_attr1, edge_attr2 = data
                x1 = torch.tensor(x1, dtype=torch.long, device=device)
                x2 = torch.tensor(x2, dtype=torch.long, device=device)
                edge_index1 = torch.tensor(edge_index1, dtype=torch.long, device=device)
                edge_index2 = torch.tensor(edge_index2, dtype=torch.long, device=device)
                if edge_attr1 != None:
                    edge_attr1 = torch.tensor(edge_attr1, dtype=torch.long, device=device)
                    edge_attr2 = torch.tensor(edge_attr2, dtype=torch.long, device=device)
                data = [x1, x2, edge_index1, edge_index2, edge_attr1, edge_attr2]
                prediction = model(data)
                cossim = F.cosine_similarity(prediction[0], prediction[1])
                graph_vec_1, graph_vec_2 = prediction[0], prediction[1]
                graph_group_1.append(graph_vec_1)
                graph_group_2.append(graph_vec_2)
                posloss = posloss + criterion2(cossim, label)

            negloss = 0
            neg_count = 0
            for i in range(len(graph_group_1)):
                best_hard_negative = None
                best_sim = -1  # 记录最相似的负样本
                for j in range(len(graph_group_1)):
                    if i == j or taskid_list[i] == taskid_list[j]:
                        continue  # 跳过相同样本或相同任务 ID 的样本

                    cossim = F.cosine_similarity(graph_group_1[i], graph_group_2[j])
                    if cossim > best_sim:  # 选取最相似的负样本
                        best_sim = cossim
                        best_hard_negative = graph_group_2[j]

                if best_hard_negative is not None:
                    negloss += criterion2(F.cosine_similarity(graph_group_1[i], best_hard_negative), labelneg)
                    neg_count += 1

            negloss = negloss / (neg_count if neg_count > 0 else 1)
            posloss = posloss / len(graph_group_1)
            loss = negloss + posloss
            loss.backward()
            optimizer.step()
            epochs.set_description("Epoch (Loss=%g)" % round(loss.item(), 8))
        logger.info("  Num epoch = %d \n", epoch)
        logger.info(" Total loss= %g \n", round(loss.item(), 8))
        if options.eval_mode:
            result = test(eval_iter, device, model, options.mode)
            logger.info(result)
            if result["F1"] > temp_best_F1:
                temp_best_F1 = result["F1"]
                logger.info("***** Saving model *****")
                torch.save(model.state_dict(), model_path)
        else:
            logger.info("***** Saving model *****")
            torch.save(model.state_dict(), model_path)

if options.test_mode:
    model = models.GMNnet(vocablen, embedding_dim=100, num_layers=num_layers, device=device).to(device)
    model_path = sys.path[0] + '../saved_model/' + options.model_path
    model.load_state_dict(torch.load(model_path))
    logger.info("***** Running model initialization *****")
    logger.info("Test Model Path: %s", model_path)
    model.eval()

    # 只评估一个完整的 mixlang 测试集
    test_iter = open_v('../saved_var/new_test/test_iter-mix-400-graph_mode-no_global-10-1-pruning-less-0.4-full')  # 你的路径需确认
    result = test(test_iter, device=device, model=model, mode='fullmode')
    logger.info("***** Single Test Set Result *****")
    logger.info(result)
    logger.info("Precision: %g", result["precision"])
    logger.info("Recall: %g", result["recall"])
    logger.info("F1: %g", result["F1"])

