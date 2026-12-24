"""Compact RGB network. No batch-dependent layers or random hidden masks."""
import torch
from torch import nn

def make_model(c):
    def block(inp,out,stride):
        return nn.Sequential(nn.Conv2d(inp,out,3,stride,1,bias=False),
                             nn.GroupNorm(4,out),nn.ReLU())
    return nn.Sequential(block(3,16,2),block(16,32,2),block(32,32,1),
                         nn.Flatten(),nn.Linear(512,96),nn.ReLU(),nn.Linear(96,c))
