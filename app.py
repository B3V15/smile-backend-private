import json, torch, torch.nn as nn, torch.nn.functional as F
import streamlit as st
from huggingface_hub import hf_hub_download

st.title("😊 Smile AI v.9.0.0 Pro")
st.caption("I think, chat and create.")

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = nn.MultiheadAttention(n_embd, n_head, batch_first=True)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4*n_embd), nn.GELU(), nn.Linear(4*n_embd, n_embd))
    def forward(self, x):
        a,_ = self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x

class ProModel(nn.Module):
    def __init__(self, vocab_size, n_embd=256, n_head=4, n_layer=6, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        logits = self.head(self.ln_f(x))
        return logits, None

@st.cache_resource
def load_model():
    token = st.secrets["HF_TOKEN"]
    vocab_path = hf_hub_download("B3V15/smile-ai-pro-database", "vocab.json", token=token)
    bin_path = hf_hub_download("B3V15/smile-ai-pro-database", "smile_pro.bin", token=token)
    v = json.load(open(vocab_path))
    stoi, itos = v["stoi"], {int(k):val for k,val in v["itos"].items()}
    model = ProModel(len(stoi))
    model.load_state_dict(torch.load(bin_path, map_location="cpu"))
    model.eval()
    return model, stoi, itos

model, stoi, itos = load_model()

def generate(prompt, max_new=80, temp=0.8):
    text = f"User: {prompt}\nPro:"
    ids = [stoi[w] for w in text.split() if w in stoi]
    if not ids:
        ids = [stoi.get("User:", 0)]
    x = torch.tensor([ids], dtype=torch.long)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            logits,_ = model(x[:, -64:])
            probs = F.softmax(logits[0,-1]/temp, dim=-1)
            nxt = torch.multinomial(probs, 1).item()
            word = itos.get(nxt, "")
            if word == "User:":
                break
            out.append(word)
            x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
    return " ".join(out).strip() or "Hello! How are you?"

if "msgs" not in st.session_state:
    st.session_state.msgs = []

for role, msg in st.session_state.msgs:
    st.chat_message(role).write(msg)

if prompt := st.chat_input("Ask Smile Pro... e.g. generate a story of a monkey in a school"):
    st.session_state.msgs.append(("user", prompt))
    st.chat_message("user").write(prompt)
    with st.spinner("Thinking..."):
        reply = generate(prompt)
    st.session_state.msgs.append(("assistant", reply))
    st.chat_message("assistant").write(reply)
