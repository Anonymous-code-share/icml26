import torch
import torch.nn as nn
import torch.nn.functional as F
from .hyptorch import nn as hypnn
from .manifolds import PoincareBall


def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
 
    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx


def get_children_np(data, starting=1023, kmin=100, kmax=900):
    # torch.seed(10)
    import random

    k = random.randint(kmin, kmax)
    idknn = knn(data[:, :3, :], k)
    # print(idknn.shape)
    pos_child = data[:, :, :k]

    for id in range(data.shape[0]):
        starting_point = random.randint(0, starting)
        pos_child[id, :, :] = data[id, :, idknn[id, starting_point, :]]

    mar = 1000. / k
    return pos_child, k


def get_children_np2(data, starting=1023, kmin=0.1, kmax=0.9):
    # torch.seed(10)
    import random
    kmin = torch.ceil(torch.tensor(kmin*starting))
    kmax = torch.ceil(torch.tensor(kmax*starting))
    k = random.randint(kmin, kmax)
    idknn = knn(data[:, :3, :], k)
    # print(idknn.shape)
    pos_child = data[:, :, :k]
    for id in range(data.shape[0]):
        starting_point = random.randint(0, starting)
        pos_child[id, :, :] = data[id, :, idknn[id, starting_point, :]]
    return pos_child, k


def hyper_dis_by_npoints(npart,npoints):
    # 用以表示层次性
    npoint = npoints+1
    a = torch.tensor((npoint-npart)/npoint)
    d = torch.log((1+a)/(1-a))
    # print(d)
    # 用点数比值表示模长，求固定的双曲距离约束
    # 上下公式等价
    # d = 2 * torch.arctanh(torch.tensor(a))
    # print(d)
    return d



def info_nce_loss(anchor_features, positive_features, temperature=0.7):
    batch_size, feature_dim = anchor_features.shape  # B C

    # L2归一化
    anchor_normalized = F.normalize(anchor_features, dim=1)  # B C
    positive_normalized = F.normalize(positive_features, dim=1)  # B C

    # 计算锚点和正样本之间的相似度（余弦相似度）
    positive_logits = torch.einsum('nc,nc->n', [anchor_normalized, positive_normalized]).unsqueeze(
        1) / temperature  # B 1

    # 计算锚点和所有负样本之间的相似度
    negative_logits = torch.einsum('nc,kc->nk', [anchor_normalized, positive_normalized]) / temperature  # B B

    # 将正样本logits和负样本logits合并为logits矩阵，正样本logits为第一列
    logits = torch.cat([positive_logits, negative_logits], dim=1)  # B (1+B) # 正样本分数全放在第一列，因此下面的标签为0

    # 创建目标标签，正样本的索引是0
    labels = torch.zeros(batch_size).to(dtype=torch.long).to(anchor_features.device)

    # 计算交叉熵损失
    loss = F.cross_entropy(logits, labels)

    return loss



class dual_space_losses6(nn.Module):
    def __init__(self, embedding=1024, c=1):
        super(dual_space_losses6, self).__init__()
        self.tp = hypnn.ToPoincare(c=c, ball_dim=embedding)
        self.ball = PoincareBall(c=1.0,dim=embedding)
        self.hyperbolic_dis = hypnn.HyperbolicDistanceLayer(c=c)

    def forward(self, part, object, part_num, object_num):
        batch_size = object.size(0) // 2
        r_part = hyper_dis_by_npoints(part_num,object_num)
        r_object = hyper_dis_by_npoints(object_num,object_num)
        hyper_part = self.tp(part)
        hyper_object = self.tp(object)
        dist_part = self.hyperbolic_dis(hyper_part,torch.zeros_like(hyper_part))
        dist_object = self.hyperbolic_dis(hyper_object,torch.zeros_like(hyper_object))
        dist_object_part = self.hyperbolic_dis(hyper_object,hyper_part)
        # 将不同的样本固定在不同的层次上
        hierarch_loss = torch.abs(dist_object - r_object) + torch.abs(dist_part - r_part) + torch.abs(dist_object_part)
        # 不同的partial不需要在双曲空间中拉远，只需要在各自层次的超球空间中对比
        part1, part2 = part.split(batch_size, dim=0)
        sphere_loss = info_nce_loss(part1, part2, temperature=0.7)
        return sphere_loss.mean(), hierarch_loss.mean()


if __name__ == '__main__':
    input = torch.randn((8,1024))
    input2 = torch.randn((8,1024))

    loss = dual_space_losses6(embedding=1024, c=1)
    l1,l2 = loss(input, input2, 368, 1024)
    print(l1)
    print(l1.size())
    print(l2)
    print(l2.size())