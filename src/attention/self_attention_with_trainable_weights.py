import torch

inputs = torch.tensor(
    [[0.43, 0.15, 0.89],
    [0.55, 0.87, 0.66],
    [0.57, 0.85, 0.64],
    [0.22, 0.58, 0.33],
    [0.77, 0.25, 0.10],
    [0.05, 0.80, 0.55]]
)

x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

# Initialize the k, q and v matrices.
torch.manual_seed(123)
W_query     = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key       = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value     = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

# Next, we compute the query, key and value vectors for the input x_2.
query_2 = x_2 @ W_query
key_2   = x_2 @ W_key
value_2 = x_2 @ W_value
print("Query vector:", query_2)

# All keys and values:
keys = inputs @ W_key
values = inputs @ W_value
print("keys.shape:", keys.shape)
print("values.shape:", values.shape)

keys_2 = keys[1]
attn_score_22 = query_2.dot(keys_2)
print("Attention score for x_2 with itself:", attn_score_22)

# Generalizing this via matrix multiplication:
attn_scrores_2 = query_2 @ keys.T
print("Attention scores for x_2 with all keys:", attn_scrores_2)

d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scrores_2 / (d_k ** 0.5), dim=-1)
print("Attention weights for x_2:", attn_weights_2)

context_vec_2 = attn_weights_2 @ values
print("Context vector for x_2:", context_vec_2)

# Section 3.4: Implementing self-attention as a class with trainable weights
print("Implementing self attention with nn.Parameter:")
import torch.nn as nn
import torch
class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        d = keys.shape[-1]**0.5

        # Calculate attention scores and weights
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / d, dim=-1)
        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in, d_out)
print(sa_v1(inputs))

print("Implementing self attention with nn.Linear:")
class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        d = keys.shape[-1]**0.5

        # Calculate attention scores and weights
        attn_scores = queries @ keys.T
        attn_weights = torch.softmax(attn_scores / d, dim=-1)
        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in, d_out)
print(sa_v2(inputs))

# Exercise 3.1: Transferring weights from SelfAttention_v2 to SelfAttention_v1
# First, print the weights of SelfAttention_v2 and SelfAttention_v1
print("SelfAttention_v2 weights:")
print("W_query:", sa_v2.W_query.weight)
print("W_key:", sa_v2.W_key.weight)
print("W_value:", sa_v2.W_value.weight)

print("SelfAttention_v1 weights:")
print("W_query:", sa_v1.W_query)
print("W_key:", sa_v1.W_key)
print("W_value:", sa_v1.W_value)

# Transfer weights from SelfAttention_v2 to SelfAttention_v1
sa_v1.W_query.data = sa_v2.W_query.weight.T.data.clone()
sa_v1.W_key.data = sa_v2.W_key.weight.T.data.clone()
sa_v1.W_value.data = sa_v2.W_value.weight.T.data.clone()

print("SelfAttention_v1 weights after transfer:")
print("W_query:", sa_v1.W_query)
print("W_key:", sa_v1.W_key)
print("W_value:", sa_v1.W_value)

print(sa_v1(inputs))