#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@Author: Yue Wang
@Contact: yuewangx@mit.edu
@File: model.py
@Time: 2018/10/13 6:35 PM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNet_main(nn.Module):
    def __init__(self, num_classes=40, embedding=1024):
        super(PointNet_main, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv5 = nn.Conv1d(128, embedding, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(embedding)
        self.linear1 = nn.Linear(embedding, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(0.5)
        self.linear2 = nn.Linear(512, num_classes)

    def forward(self, x):
        B, N, C = x.shape
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        emb = F.adaptive_max_pool1d(x, 1).squeeze()
        x = F.relu(self.bn6(self.linear1(emb)))
        x = self.dp1(x)
        x = self.linear2(x)
        return x,emb


class PointNet_main2(nn.Module):
    def __init__(self, num_classes=10, embedding=1024):
        super(PointNet_main2, self).__init__()
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
        self.conv4 = nn.Conv1d(128, 128, kernel_size=1, bias=False)
        self.conv5 = nn.Conv1d(128, 256, kernel_size=1, bias=False)
        self.conv6 = nn.Conv1d(256, 256, kernel_size=1, bias=False)
        self.conv7 = nn.Conv1d(256, 512, kernel_size=1, bias=False)
        self.conv8 = nn.Conv1d(512, 512, kernel_size=1, bias=False)
        self.conv9 = nn.Conv1d(512, embedding, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(128)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(256)
        self.bn6 = nn.BatchNorm1d(256)
        self.bn7 = nn.BatchNorm1d(512)
        self.bn8 = nn.BatchNorm1d(512)
        self.bn9 = nn.BatchNorm1d(embedding)
        self.linear1 = nn.Linear(embedding, 512, bias=False)
        self.bnl1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout()
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bnl2 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout()
        self.linear3 = nn.Linear(256, 128, bias=False)
        self.bnl3 = nn.BatchNorm1d(128)
        self.dp3 = nn.Dropout()
        self.linear4 = nn.Linear(128, num_classes)

    def forward(self, x):
        B, N, C = x.shape
        y = sin(x)
        x = torch.cat([x, y], dim=0)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = F.relu(self.bn7(self.conv7(x)))
        x = F.relu(self.bn8(self.conv8(x)))
        x = F.relu(self.bn9(self.conv9(x)))
        x = F.adaptive_max_pool1d(x, 1).squeeze()
        x = F.relu(self.bnl1(self.linear1(x)))
        x = self.dp1(x)
        x = F.relu(self.bnl2(self.linear2(x)))
        x = self.dp2(x)
        x = F.relu(self.bnl3(self.linear3(x)))
        x = self.dp3(x)
        x = self.linear4(x)
        chunks = torch.split(x, split_size_or_sections=B, dim=0)
        x_splits = chunks[0]
        y_splits = chunks[1]
        return x_splits, y_splits


def pointNet(num_classes=10, **kwargs) -> PointNet_main:
    return PointNet_main(num_classes=num_classes)


if __name__ == '__main__':
    input = torch.randn((8,3,1024))
    label = torch.randn(8,16)
    model = pointNet(num_classes=40)
    output= model(input)
    print(output)
    print(output.size())
