import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from transformer_blocks import Block


# print("Demo of Transformer Block Functionality")
# print("Torch version:", torch.__version__)
# print("CUDA available:", torch.cuda.is_available())
# print("GPU count:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")


corpus = [
    "hello friends how are you",
    "the tea is very hot",
    "my name is Aarohi",
    "the roads of Delhi are busy",
    "it is raining in Mumbai",
    "the train is late again",
    "i love eating samosas and drinking tea",
    "holi is my favorite festival",
    "diwali brings lights and sweets",
    "india won the cricket match"
]

corpus = [sentence+" <END>" for sentence in corpus]
text = " ".join(corpus)
# print("Corpus (in characters):", text)

words = list(set(text.split()))
# print("Vocabulary (in words):", words)
print("Vocabulary size:", len(words)) # 42

word2idx = {word: idx for idx , word in enumerate(words)}
# print("Word to Index mapping:", word2idx)

data = torch.tensor([word2idx[word] for word in text.split()], dtype=torch.long)
# print("Data tensor:", data)
print("Tensor Data length:", len(data)) #62


block_size = 6  # context length
embedding_dim = 32
num_heads = 2
num_layers = 2
lr = 1e-3
epochs = 2000

def get_batch(batch_size=16):
    ix = torch.randint(len(data) - 6, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1: i+block_size+1] for i in ix])
    return x, y

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(len(words), embedding_dim) # 42, 32
        self.position_embedding = nn.Embedding(block_size, embedding_dim) # 6, 32
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, num_heads) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, len(words)) # 32, 42

    def forward(self, idx, targets=None):
        B, T = idx.shape # 16, 6
        token_emb = self.token_embedding(idx) # (B, T, embedding_dim) 16, 6,32
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device)) # (T, embedding_dim) 6,32
        x = token_emb + pos_emb # (B, T, embedding_dim)
        x = self.blocks(x) # (B, T, embedding_dim)
        x = self.ln_f(x) # (B, T, embedding_dim)
        logits = self.head(x) # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape # 16, 6, 42
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens): # Hello
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond) # (B, T, C)
            logits = logits[:, -1, :] # raw output
            probs = F.softmax(logits, dim=-1) # 0-1
            next_idx = torch.multinomial(probs, num_samples=1) # find next word
            idx = torch.cat((idx, next_idx), dim=1) # append to sequence
        return idx
    
model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
for epoch in range(epochs):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")



context = torch.tensor([[word2idx["hello"]]], dtype=torch.long)
output_indices = model.generate(context, max_new_tokens=15)[0].tolist()
print("Generated sequence of word indices:", output_indices)
print("Generated sequence of words:", [words[i] for i in output_indices])