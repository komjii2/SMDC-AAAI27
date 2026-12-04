from torch.utils.data import Dataset
import torch.nn.functional as F
import random, torch
import numpy as np

class CustomDataset_Representaion(Dataset):
    def __init__(self, pt_path1, pt_path2, split, shuffle="distribution", ratio=100):
        """
        Args:
            pt_path (str): directory of where representation stored
            split (str): set of one of split set {split|'train', 'test', 'val', 'restval'}
        """
        self.pt_path1 = pt_path1
        self.pt_path2 = pt_path2
        self.split = split
        
        self.src_embs = torch.load(self.pt_path1)
        self.tgt_embs = torch.load(self.pt_path2)
        if ratio != 100:
            total_len = len(self.src_embs)
            select_len = int(total_len*ratio/100)
            idxs = np.random.choice(range(0, total_len), select_len, replace=False)
            idxs.sort()
            self.src_embs = self.src_embs[idxs]
            self.tgt_embs = self.tgt_embs[idxs]
        self.shuffle = shuffle
    def get_total_embs(self):
        return self.src_embs, self.tgt_embs
    def __len__(self):
        return len(self.src_embs)

    def __getitem__(self, idx):
        if self.split == "train" and self.shuffle == "distribution":
            tgt_idx = (idx + random.randint(0, len(self.src_embs))) % len(self.src_embs)
            #print("text_idx", text_idx)
            #print(self.src_embs[idx].size(), self.tgt_embs[tgt_idx].size())
            #input()
            src_emb = F.normalize(self.src_embs[idx], p=2, dim=0)
            tgt_emb = F.normalize(self.tgt_embs[tgt_idx], p=2, dim=0)
            #print(src_emb.size(), tgt_emb.size())
            #input()
            return src_emb, tgt_emb, idx
        else:
            src_emb = F.normalize(self.src_embs[idx], p=2, dim=0)
            tgt_emb = F.normalize(self.tgt_embs[idx], p=2, dim=0)
            return src_emb, tgt_emb, idx
    #def update(self, embs):
    #    self.tgt_embs = embs
