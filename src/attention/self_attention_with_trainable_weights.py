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

# Section 3.5: Causal attention
# Create weight matrix
queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)

# Create causal mask
context_length = attn_scores.shape[0]
mask_simple = torch.tril(torch.ones(context_length, context_length))
print(mask_simple)

# Apply causal mask to attention scores
masked_simple = attn_weights * mask_simple
print(masked_simple)

# Normalize masked attention weights
row_sums = masked_simple.sum(dim=-1, keepdim=True)
masked_simple_norm = masked_simple / row_sums
print(masked_simple_norm)

# More efficient implementation with fewer steps using -inf
mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
print(masked)

attn_weights = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
print(attn_weights)

# Section 3.5.2: Dropout
print("\nDropout example:")
torch.manual_seed(123)
dropout = nn.Dropout(0.5)
example = torch.ones(6, 6)
print(dropout(example))

torch.manual_seed(123)
print(dropout(attn_weights))

# Section 3.5.3: Implementing a compact causal attention class
batch = torch.stack((inputs, inputs), dim=0)
print("Batch shape:", batch.shape)

class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask",
                            torch.triu(torch.ones(context_length, context_length),
                            diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)

        attn_weights = torch.softmax(attn_scores / self.d_out**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec

torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(d_in, d_out, context_length, 0.0)
context_vecs = ca(batch)
print("context_vecs.shape:", context_vecs.shape)

# Section 3.6: Multi-head attention
class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList([
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias=qkv_bias)
            for _ in range(num_heads)
        ])

    def forward(self, x):
        return torch.cat([head(x) for head in self.heads], dim=-1)

torch.manual_seed(123)
context_length = batch.shape[1]
d_in, d_out = 3, 2
mha = MultiHeadAttentionWrapper(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs_mha = mha(batch)
print(context_vecs_mha)
print("context_vecs_mha.shape:", context_vecs_mha.shape)

# Section 3.6.2: Implementing multi-head attention with weigh splits
class MultiHeadAttention(nn.Module):
    def __init__(self,
                 d_in,
                 d_out, 
                 context_length, 
                 dropout, 
                 num_heads, 
                 qkv_bias=False):
        super().__init__()
        assert (d_out % num_heads == 0), \
                "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask",
                            torch.triu(torch.ones(context_length, context_length),
                            diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1,2)
        queries = queries.transpose(1,2)
        values = values.transpose(1,2)

        attn_scores = queries @ keys.transpose(2,3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context_vec = (attn_weights @ values).transpose(1,2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec

torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=2)
context_vecs = mha(batch)
print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)