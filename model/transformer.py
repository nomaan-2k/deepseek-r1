import torch
from torch import nn
import torch.nn.functional as F

class Sparse_FFN(nn.Module):
    def __init__(self):
        return

    def forward(self,X, weights):    #(B,seq_len,d_model)
        X = torch.matmul()
        return #(B,seq_len,d_model)


class TopkRouter(nn.Module):
    def __init__(self,d_model,num_experts,sparsity,enable_noise=False):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.sparsity = sparsity
        self.enable_noise = enable_noise

        self.route_linear = nn.Linear(self.d_model,self.num_experts)
        if enable_noise:
            self.noise_linear = nn.Linear(self.d_model,self.num_experts)

    
    def forward(self,X):     #(B,seq_len,d_model)
        logits = self.route_linear(X)    #(B,seq_len,num_experts)

        if self.enable_noise:
            #noise calculation
            noise_logits = self.noise_linear(X) #(B,seq_len,num_experts)
            noise = torch.randn_like(logits)*F.softplus(noise_logits)
            logits += noise

        _,topk_indices = torch.topk(logits,k=self.sparsity,dim=-1)
        weights = torch.full_like(logits,-torch.inf)
        weights[topk_indices]=logits[topk_indices]
        weights = weights.softmax(dim=-1)
        
        return weights,topk_indices #(B,seq_len,num_experts)
    

class MoE(nn.Module):
    def __init__(self,d_model,num_experts,sparsity):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.sparsity = sparsity

        self.W_routing = nn.Linear(self.d_model,self.num_experts)
        self.W = nn.Lin


        return

    def route(self,X):     #(B,seq_len,d_model)

        expert_score = torch.matmul(X,self.W_routing)    #(B,seq_len,num_experts)
        _,topk_indices = torch.topk(expert_score,k=self.sparsity,dim=-1)
        weights = torch.full_like(expert_score,-torch.inf)
        weights[topk_indices]=expert_score[topk_indices]
        weights = weights.softmax(dim=-1)
        
        return weights  #(B,seq_len,num_experts)

    def forward(self,X):     #(B,seq_len,d_model)

        weights = self.route(X)  #(B,seq_len,num_experts)


        return               #(B,seq_len,d_model)

class RMSNorm(nn.Module):
    def __init__(self,dim,eps):
        super().__init__()
        self.dim=dim
        self.gamma = nn.Parameter(torch.ones(dim))  #(d_model)
        self.eps=eps    #scalar
        return

    def forward(self,X):    #(B,seq_len,d_model)
        assert self.dim == X.shape[-1], f"Invalid Input, normalization dimension must be {self.dim}, instead of {X.shape[-1]}"
        X = X/torch.sqrt(torch.sum(X*X,dim=-1)/self.dim + self.eps)

        return X*self.gamma

class MultiHeadLatentAttention(nn.Module):  
    def __init__(self,n_heads,d_model,d_c,dropout):
        super().__init__()
        assert d_model%n_heads==0 ,f"invalid d_model, d_model/n_heads is non zero"

        self.d_model = d_model
        self.h = n_heads
        self.d_k = self.d_model//self.d_k
        self.d_c = d_c
        self.dropout = nn.Dropout(dropout)

        self.Wq = nn.Linear(d_model,d_model)    
        self.Wdkv = nn.Linear(d_model,d_c)
        self.Wuk = nn.Linear(d_c,d_model)
        self.Wuv = nn.Linear(d_c,d_model)
        self.Wo = nn.Linear(d_model,d_model)

        return

    @staticmethod
    def attention(q,k,v,mask,dropout:nn.Dropout):     #(B,n_heads,seq_len,d_k)
        d_k=k.shape[-1]
        attention_scores=torch.matmul(q,torch.transpose(k,-2,-1))/torch.sqrt(d_k)   #(B,n_heads,seq_len,seq_len)

        if mask is not None:
            assert mask.shape!=attention_scores.shape[-2:], f"Invalid mask, mask shape must be {attention_scores.shape[-2:]}"
            attention_scores += mask

        attention_scores = attention_scores.softmax(dim=-1)

        if dropout is not None:
            attention_scores = dropout(attention_scores)        
        
        return torch.matmul(attention_scores,v),attention_scores    #(B,n_heads,seq_len,d_k)


    def forward(self,X,mask):    #(B,seq_len,d_model)

        query = self.Wq(X).reshape(X[0],X[1],self.h,self.d_k).transpose(1,2)    #(B,n_heads,seq_len,d_k)
        Ckv = self.Wdkv(X)
        key = self.Wuk(Ckv).reshape(Ckv[0],Ckv[1],self.h,self.d_k).transpose(1,2)   #(B,n_heads,seq_len,d_k)
        value = self.Wuv(Ckv).reshape(Ckv[0],Ckv[1],self.h,self.d_k).transpose(1,2) #(B,n_heads,seq_len,d_k)

        #get context vectors
        X_c,self.attention_scores = MultiHeadLatentAttention.attention(query,key,value,mask,self.dropout) #(B,n_heads,seq_len,d_k)
        X_c = X_c.transpose(1,2)
        X_c = X_c.reshape(X_c[0],X_c[1],self.d_model)
        
        return self.Wo(X_c)    #(B,seq_len,d_model)