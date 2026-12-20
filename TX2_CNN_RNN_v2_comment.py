import os, re, random
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# ================= 1. SETUP & KHUNG TRAIN/EVAL DÙNG CHUNG =================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def forward_batch(model, batch):
    # Tự nhận diện batch CNN (x, y) hay batch RNN (x, lengths, y)
    if len(batch) == 2:
        return model(batch[0].to(DEVICE)), batch[1].to(DEVICE)
    return model(batch[0].to(DEVICE), batch[1].to(DEVICE)), batch[2].to(DEVICE)

@torch.no_grad()                          # Bắt buộc: tắt tính gradient khi eval
def evaluate(model, loader, crit):
    model.eval()                          # Bắt buộc: tắt Dropout, cố định BatchNorm
    loss_sum, yt, yp = 0.0, [], []
    for batch in loader:
        out, y = forward_batch(model, batch)
        loss_sum += crit(out, y).item() * y.size(0)
        yt.extend(y.cpu().numpy())
        yp.extend(out.argmax(1).cpu().numpy())
    yt, yp = np.array(yt), np.array(yp)
    return loss_sum / len(yt), (yt == yp).mean(), yt, yp

def fit(model, tr_ld, va_ld, epochs=10, lr=1e-3, patience=3, clip=None, ckpt="best.pt"):
    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, wait = float("inf"), 0

    for ep in range(1, epochs + 1):
        model.train()                     # Bật chế độ train
        tr_loss, ok, n = 0.0, 0, 0
        for batch in tr_ld:
            opt.zero_grad()               # 1. Xóa gradient cũ
            out, y = forward_batch(model, batch)  # 2. Lan truyền xuôi
            loss = crit(out, y)           # 3. Tính loss
            loss.backward()               # 4. Lan truyền ngược
            if clip:                      # (RNN) Cắt gradient chống bùng nổ
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()                    # 5. Cập nhật trọng số
            tr_loss += loss.item() * y.size(0)
            ok += (out.argmax(1) == y).sum().item(); n += y.size(0)

        va_loss, va_acc, _, _ = evaluate(model, va_ld, crit)
        print(f"Ep {ep:02d} | tr_loss {tr_loss/n:.4f} acc {ok/n:.4f} | va_loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_loss < best:                # Lưu checkpoint tốt nhất theo val_loss
            best, wait = va_loss, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= patience: break    # Early stopping

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))  # Nạp lại trọng số tốt nhất

def test_report(model, te_ld, names=None):
    loss, acc, yt, yp = evaluate(model, te_ld, nn.CrossEntropyLoss())
    print(f"TEST Acc: {acc*100:.2f}% | Macro-F1: {f1_score(yt, yp, average='macro'):.4f}")
    print(classification_report(yt, yp, target_names=names, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(yt, yp))

# ================= 2A. NHÁNH CNN CHO ẢNH =================
def get_img_loaders(data_dir, img_size=32, bs=64):
    # Tập val/test KHÔNG augment; chỉ augment tập train
    tf_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    tf_train = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),            # Không dùng VerticalFlip cho xe/phương tiện
        transforms.RandomCrop(img_size, padding=4),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    full_tr = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=tf_train)
    full_va = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=tf_eval)
    te_ds   = datasets.ImageFolder(os.path.join(data_dir, "test"),  transform=tf_eval)

    # Chia train/val phân tầng (stratify) để giữ nguyên tỉ lệ lớp
    tr_i, va_i = train_test_split(np.arange(len(full_tr)), test_size=0.2,
                                  stratify=full_tr.targets, random_state=42)
    return (DataLoader(Subset(full_tr, tr_i), bs, shuffle=True),
            DataLoader(Subset(full_va, va_i), bs, shuffle=False),
            DataLoader(te_ds,                 bs, shuffle=False), full_tr.classes)

class SimpleCNN(nn.Module):
    def __init__(self, in_ch=3, num_classes=4, base=32):
        super().__init__()
        self.net = nn.Sequential(
            # Khối 1: Conv -> BN -> ReLU -> MaxPool
            nn.Conv2d(in_ch, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(), nn.MaxPool2d(2),
            # Khối 2
            nn.Conv2d(base, base*2, 3, padding=1), nn.BatchNorm2d(base*2), nn.ReLU(), nn.MaxPool2d(2),
            # Khối 3
            nn.Conv2d(base*2, base*4, 3, padding=1), nn.BatchNorm2d(base*4), nn.ReLU(),
            # GAP: tự ép về (B, base*4, 1, 1) -> không cần tính tay kích thước Flatten
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(base*4, num_classes)
        )
    def forward(self, x): return self.net(x)

# ================= 2B. NHÁNH RNN CHO VĂN BẢN =================
def tokenize(s): return re.findall(r"[\w_]+", str(s).lower())

class Vocab:
    def __init__(self, texts, min_freq=2):
        # Chỉ xây từ điển trên tập TRAIN; <pad>=0, <unk>=1
        cnt = Counter(w for t in texts for w in tokenize(t))
        self.stoi = {"<pad>": 0, "<unk>": 1}
        for w, c in cnt.items():
            if c >= min_freq: self.stoi[w] = len(self.stoi)
    def __len__(self): return len(self.stoi)
    def encode(self, s, max_len=200):
        ids = [self.stoi.get(w, 1) for w in tokenize(s)[:max_len]]
        return ids or [1]

class TextDS(Dataset):
    def __init__(self, texts, labels, vocab, max_len=200):
        self.x = [vocab.encode(t, max_len) for t in texts]
        self.y = list(labels)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

def collate_text(batch):
    # Đệm (pad) bằng 0 về độ dài câu dài nhất trong batch, trả về (x, lengths, y)
    lens = torch.tensor([len(s) for s, _ in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(lens.max()), dtype=torch.long)
    for i, (s, _) in enumerate(batch): x[i, :len(s)] = torch.tensor(s)
    y = torch.tensor([lab for _, lab in batch], dtype=torch.long)
    return x, lens, y

def get_text_loaders(tr_csv, va_csv, te_csv, max_len=200, bs=64):
    dtr, dva, dte = pd.read_csv(tr_csv), pd.read_csv(va_csv), pd.read_csv(te_csv)
    vocab = Vocab(dtr["text"], min_freq=2)
    tr_ld = DataLoader(TextDS(dtr["text"], dtr["label"], vocab, max_len), bs, True,  collate_fn=collate_text)
    va_ld = DataLoader(TextDS(dva["text"], dva["label"], vocab, max_len), bs, False, collate_fn=collate_text)
    te_ld = DataLoader(TextDS(dte["text"], dte["label"], vocab, max_len), bs, False, collate_fn=collate_text)
    return tr_ld, va_ld, te_ld, vocab

class TextRNN(nn.Module):
    def __init__(self, vocab_size, num_classes=2, emb=128, hid=64, cell="lstm", bi=True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(emb, hid, batch_first=True, bidirectional=bi)
        dim = hid * (2 if bi else 1)
        self.att = nn.Linear(dim, 1)              # Chấm điểm Attention cho từng token
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x, lens):
        out, _ = self.rnn(self.drop(self.emb(x))) # (B, T, dim)
        # Mask = True tại token thật, False tại vị trí <pad>
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lens[:, None]
        scores = self.att(out).squeeze(-1).masked_fill(~mask, -1e4)  # Che <pad> trước softmax
        w = F.softmax(scores, dim=1)              # Trọng số chú ý (B, T)
        z = (out * w[..., None]).sum(1)           # Vector đại diện câu (B, dim)
        return self.fc(self.drop(z))

# ================= 3. DEMO CHẠY THỬ NHANH =================
if __name__ == "__main__":
    set_seed(42)
    # Demo CNN (khi thi thay bằng: tr_ld, va_ld, te_ld, names = get_img_loaders("data/vehicles"))
    ds_img = torch.utils.data.TensorDataset(torch.randn(32, 3, 32, 32), torch.randint(0, 4, (32,)))
    ld_img = DataLoader(ds_img, batch_size=16, shuffle=True)
    cnn = SimpleCNN(in_ch=3, num_classes=4, base=16).to(DEVICE)
    fit(cnn, ld_img, ld_img, epochs=2, lr=1e-3, ckpt="cnn.pt")
    test_report(cnn, ld_img)

    # Demo RNN (khi thi thay bằng: tr_ld, va_ld, te_ld, vocab = get_text_loaders(...))
    texts = ["đồ_ăn rất ngon", "phục_vụ quá tệ"] * 16
    labels = [1, 0] * 16
    vocab = Vocab(texts, min_freq=1)
    ld_txt = DataLoader(TextDS(texts, labels, vocab), batch_size=8, shuffle=True, collate_fn=collate_text)
    rnn = TextRNN(len(vocab), num_classes=2, emb=32, hid=32, cell="lstm", bi=True).to(DEVICE)
    fit(rnn, ld_txt, ld_txt, epochs=2, lr=2e-3, clip=1.0, ckpt="rnn.pt")
    test_report(rnn, ld_txt)
