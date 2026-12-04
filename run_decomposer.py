import torch
import argparse, os
from tqdm import tqdm

import numpy as np
import random
from setproctitle import *
from mydataset import CustomDataset_Representaion
from decomposer import Decomposer
from loss_util import *
from eval_util import *

@torch.no_grad()
def eval(decomposer, z_v, z_t, args, device: str = "cuda"):
    decomposer.eval()
    z_v = z_v.to(device)  # (B, d)
    z_t = z_t.to(device)
    # 1) Decompose
    s_v, m_v, r_v, s_t, m_t, r_t = decomposer.decompose(z_v, z_t)
    
    # 2) Compose
    if args.c_split:
        z_v_hat = decomposer.compose(s_v, m_v, r_v, args.c_stoch, "img")
        z_t_hat = decomposer.compose(s_t, m_t, r_t, args.c_stoch, "txt")
    else:
        z_v_hat = decomposer.compose(s_v, m_v, r_v, args.c_stoch, "none")
        z_t_hat = decomposer.compose(s_t, m_t, r_t, args.c_stoch, "none")
    if args.dec_opt == "smr":
        if args.c_split:
            sr_v_hat = decomposer.compose(s_v, None, r_v, args.c_stoch, "img")
            sr_t_hat = decomposer.compose(s_t, None, r_t, args.c_stoch, "txt")
            sm_v_hat = decomposer.compose(s_v, m_v, None, args.c_stoch, "img")
            sm_t_hat = decomposer.compose(s_t, m_t, None, args.c_stoch, "txt")
        else:
            sr_v_hat = decomposer.compose(s_v, None, r_v, args.c_stoch, "none")
            sr_t_hat = decomposer.compose(s_t, None, r_t, args.c_stoch, "none")
            sm_v_hat = decomposer.compose(s_v, m_v, None, args.c_stoch, "none")
            sm_t_hat = decomposer.compose(s_t, m_t, None, args.c_stoch, "none")
    
    out = {}
    out["s_v"]=s_v
    out["m_v"]=m_v
    out["r_v"]=r_v
    
    out["s_t"]=s_t
    out["m_t"]=m_t
    out["r_t"]=r_t

    out["z_v_hat"]=z_v_hat
    out["z_t_hat"]=z_t_hat
    if args.dec_opt == "smr":
        out["sr_v_hat"]=sr_v_hat
        out["sr_t_hat"]=sr_t_hat
        out["sm_v_hat"]=sm_v_hat
        out["sm_t_hat"]=sm_t_hat

    return out

@torch.no_grad()
def eval_single(decomposer, z_v, z_t, args, device: str = "cuda"):
    decomposer.eval()
    z_v = z_v.to(device)  # (B, d)
    z_t = z_t.to(device)
    # 1) Decompose
    s_v, m_v, r_v, s_t, m_t, r_t = decomposer.decompose(z_v, z_t)
    
    
    
    out = {}
    out["s_v"]=s_v
    out["m_v"]=m_v
    out["r_v"]=r_v
    
    out["s_t"]=s_t
    out["m_t"]=m_t
    out["r_t"]=r_t


    return out

def train_decomposer(
    decomposer,
    dataloader,
    eval_dataloader,
    eval_dataset,
    args,
    device: str = "cuda",
):
    sigmoid_loss = SigLIPLoss()
    decomposer = decomposer.to(device)
    optimizer = torch.optim.AdamW(decomposer.parameters(), lr=args.learning_rate)
    mod_criterion = nn.BCEWithLogitsLoss()
    for epoch in range(args.num_epochs):
        decomposer.train()
        total_loss        =0.0
        total_loss_align  =0.0
        total_loss_mod    =0.0
        total_loss_adv    =0.0
        total_loss_recon  =0.0
        total_loss_orth   =0.0
        total_loss_swp    =0.0
        
        for batch_idx, (z_v, z_t, _) in tqdm(enumerate(dataloader), desc=f"Epoch {epoch}"):
            z_v = z_v.to(device)  # (B, d)
            z_t = z_t.to(device)

            s_v, m_v, r_v, s_t, m_t, r_t,  = decomposer.decompose(z_v, z_t)
            
            loss_align = torch.tensor(0.0, device=device)
            if "l2" in args.l_align:
                loss_align = loss_align + align_l2(s_v, s_t) #info_nce_loss(s_v, s_t)
            if "ang" in args.l_align:
                loss_align = loss_align + align_ang(s_v, s_t)
            if "info" in args.l_align:
                loss_align = loss_align + info_nce_loss(s_v, s_t)
            if "sig" in args.l_align:
                loss_align = loss_align + sigmoid_loss(s_v, s_t)
            if args.l_cs_w > 0.0:
                loss_cs = cs_aligner_loss(s_v, s_t)
            else:
                loss_cs = torch.tensor(0.0, device=device)
            if args.l_cr_w > 0.0:
                loss_cr = clip_refine_loss(s_v, s_t, z_v, z_t)
            else:
                loss_cr = torch.tensor(0.0, device=device)
            if args.l_mod_w > 0.0: 
                m_cat = torch.cat([m_v, m_t], dim=0)  # (2B, d)
                mod_labels = torch.cat([
                    torch.zeros(m_v.size(0), dtype=torch.float, device=device),
                    torch.ones(m_t.size(0), dtype=torch.float, device=device)
                ], dim=0)
                logits_mod = decomposer.classify_modality(m_cat)
                logits_mod = logits_mod.squeeze(-1)
                loss_mod = mod_criterion(logits_mod, mod_labels)
            else:
                loss_mod = torch.tensor(0.0, device=device)

            if args.l_adv_w > 0.0: 
                
                if args.dec_opt == "sr" or args.dec_opt == "smr":    
                    s_cat = torch.cat([s_v, s_t], dim=0)            
                    r_cat = torch.cat([r_v, r_t], dim=0)
                    sr_cat = torch.cat([s_cat, r_cat], dim=0)  # (4B, d)

                    mod_labels_sr = torch.cat([
                        mod_labels,  # for s
                        mod_labels   # for r
                    ], dim=0)
                    sr_rev = grad_reverse(sr_cat, lambd=1.0)
                    logits_adv = decomposer.classify_modality(sr_rev)
                    logits_adv = logits_adv.squeeze(-1)
                    loss_adv = mod_criterion(logits_adv, mod_labels_sr)
                else:
                    s_cat = torch.cat([s_v, s_t], dim=0)
                    s_rev = grad_reverse(s_cat, lambd=1.0)
                    logits_adv = decomposer.classify_modality(s_rev)

                    logits_adv = logits_adv.squeeze(-1)
                    loss_adv = mod_criterion(logits_adv, mod_labels)
            else: 
                loss_adv = torch.tensor(0.0, device=device)

            if args.l_orth_w > 0.0: 
                if args.dec_opt == "smr":
                    if args.l_orth == "dot":
                        loss_orth = ortho_loss_dot(s_v, r_v, m_v) + ortho_loss_dot(s_t, r_t, m_t)
                    else:
                        loss_orth = ortho_loss_tangent(s_v, r_v, m_v) + ortho_loss_tangent(s_t, r_t, m_t)
                else:
                    loss_orth = ortho_loss_dot(s_v, r_v, m_v) + ortho_loss_dot(s_t, r_t, m_t)
            else: 
                #print("No adv")
                loss_orth = torch.tensor(0.0, device=device)

            # 5) Reconstruction: z ≈ s + m + r
            if args.l_rec_w > 0.0:
                if args.c_split:
                    z_v_hat_rec = decomposer.compose(s_v, m_v, r_v, args.c_stoch, "img")
                    z_t_hat_rec = decomposer.compose(s_t, m_t, r_t, args.c_stoch, "txt")
                else:
                    z_v_hat_rec = decomposer.compose(s_v, m_v, r_v, args.c_stoch, "none")
                    z_t_hat_rec = decomposer.compose(s_t, m_t, r_t, args.c_stoch, "none")
                if args.l_rec == "mse":
                    loss_recon = F.mse_loss(z_v_hat_rec, z_v) + F.mse_loss(z_t_hat_rec, z_t)
                else:
                    loss_recon = align_ang(z_v_hat_rec, z_v) + align_ang(z_t_hat_rec, z_t)
            else:
                loss_recon = torch.tensor(0.0, device=device)

            # 6) Swap loss: z ≈ s' + m + r
            if args.l_swp_w > 0.0:
                if args.c_split:
                    z_v_hat_swp = decomposer.compose(s_t, m_v, r_v, args.c_stoch, "img")
                    z_t_hat_swp = decomposer.compose(s_v, m_t, r_t, args.c_stoch, "txt")
                else:
                    z_v_hat_swp = decomposer.compose(s_t, m_v, r_v, args.c_stoch, "none")
                    z_t_hat_swp = decomposer.compose(s_v, m_t, r_t, args.c_stoch, "none")
                if args.l_rec == "mse":
                    loss_swp = F.mse_loss(z_v_hat_swp, z_v) + F.mse_loss(z_t_hat_swp, z_t)
                else:
                    loss_swp = align_ang(z_v_hat_swp, z_v) + align_ang(z_t_hat_swp, z_t)
            else:
                loss_swp = torch.tensor(0.0, device=device)

            # Total loss
            loss = (
                args.l_align_w * loss_align +
                args.l_mod_w   * loss_mod   +
                args.l_adv_w   * loss_adv   +
                args.l_orth_w  * loss_orth  +
                args.l_rec_w   * loss_recon +
                args.l_swp_w   * loss_swp   +
                args.l_cs_w    * loss_cs    +
                args.l_cr_w    * loss_cr
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss_align += loss_align.item()
            total_loss_mod   += loss_mod.item()
            total_loss_adv   += loss_adv.item()
            total_loss_recon += loss_recon.item()
            total_loss_orth  += loss_orth.item()
            total_loss_swp   += loss_swp.item()
            total_loss       += loss.item()

        avg_loss_align = total_loss_align  /(len(dataloader) + 1e-8)
        avg_loss_mod   = total_loss_mod    /(len(dataloader) + 1e-8)
        avg_loss_adv   = total_loss_adv    /(len(dataloader) + 1e-8)
        avg_loss_recon = total_loss_recon  /(len(dataloader) + 1e-8)
        avg_loss_orth  = total_loss_orth   /(len(dataloader) + 1e-8)
        avg_loss_swp   = total_loss_swp /(len(dataloader) + 1e-8)
        avg_loss       = total_loss        /(len(dataloader) + 1e-8)
        print(f"[Epoch {epoch:4d}] avg_loss={avg_loss:.4f} | avg_loss_align={avg_loss_align:.5f} | avg_loss_mod={avg_loss_mod:.5f} | avg_loss_adv={avg_loss_adv:.5f} | avg_loss_recon={avg_loss_recon:.5f} | avg_loss_orth={avg_loss_orth:.5f} | avg_loss_swp={avg_loss_swp:.5f}")
        
        v_embs, t_embs = eval_dataset.get_total_embs()

        for batch_idx, (val_z_v, val_z_t, _) in tqdm(enumerate(eval_dataloader), desc=f"[EVAL] Epoch {epoch}"):
            val_out = eval(dec, val_z_v, val_z_t, args)
            if batch_idx > 0:
                val_s_vs = torch.cat([val_s_vs, val_out["s_v"]], dim=0)
                val_s_ts = torch.cat([val_s_ts, val_out["s_t"]], dim=0)
                
                val_recon_vs = torch.cat([val_recon_vs, val_out['z_v_hat']], dim=0)
                val_recon_ts = torch.cat([val_recon_ts, val_out['z_t_hat']], dim=0)
                if args.dec_opt == "smr":
                    val_recon_sr_vs= torch.cat([val_recon_sr_vs, val_out["sr_v_hat"]], dim=0)
                    val_recon_sr_ts= torch.cat([val_recon_sr_ts, val_out["sr_t_hat"]], dim=0)

                    val_recon_sm_vs= torch.cat([val_recon_sm_vs, val_out["sm_v_hat"]], dim=0)
                    val_recon_sm_ts= torch.cat([val_recon_sm_ts, val_out["sm_t_hat"]], dim=0)
            else:
                val_s_vs = val_out["s_v"]
                val_s_ts = val_out["s_t"]
                
                val_recon_vs = val_out['z_v_hat']
                val_recon_ts = val_out['z_t_hat']
                if args.dec_opt == "smr":
                    val_recon_sr_vs= val_out["sr_v_hat"]
                    val_recon_sr_ts= val_out["sr_t_hat"]

                    val_recon_sm_vs= val_out["sm_v_hat"]
                    val_recon_sm_ts= val_out["sm_t_hat"]
        
        i2t_l2m_score = l2m(val_s_vs, val_s_ts)
        i2t_rmg_score = rmg(val_s_vs, val_s_ts)
        
        t2i_l2m_score = l2m(val_s_ts, val_s_vs)
        t2i_rmg_score = rmg(val_s_ts, val_s_vs)
        print(f"s->s        : {i2t_l2m_score:8.4f} {i2t_rmg_score:8.4f} {t2i_l2m_score:8.4f} {t2i_rmg_score:8.4f}")

        i2t_l2m_score = l2m(val_recon_vs, t_embs)
        i2t_rmg_score = rmg(val_recon_vs, t_embs)
                

        print()
        torch.save(decomposer.state_dict(), f"result/{args.exp_name}/decomposer_{epoch:03}.pt")


parser = argparse.ArgumentParser()
parser.add_argument('--exp_name', type=str)
parser.add_argument('--src_emb_path', type=str) 
parser.add_argument('--tgt_emb_path', type=str)
parser.add_argument('--dim', type=int, default=768)
parser.add_argument('--dec_opt', type=str, choices=['smr', 'sm', 'sr', 's'])
parser.add_argument('--w_s_opt', type=str, default='lin_false_false')#, choices=['mlp', 'lin', 'orth', 'res']) #layeropt_biasopt_initopt
parser.add_argument('--w_m_opt', type=str, default='lin_false_false')#, choices=['mlp', 'lin', 'orth', 'res']) #layeropt_biasopt_initopt
parser.add_argument('--w_r_opt', type=str, default='lin_false_false')#, choices=['mlp', 'lin', 'orth', 'res']) #layeropt_biasopt_initopt
parser.add_argument('--w_share', type=str, choices=['smr', 'sm', 'sr', 'mr', 'r', 's', 'm', 'none'])

parser.add_argument('--l_align', type=str, choices=['sig','info', 'l2', 'ang', 'info_l2', 'info_ang', 'l2_ang', 'info_l2_ang', 'sig_l2', 'sig_ang', 'sig_l2_ang'])
parser.add_argument('--l_orth', type=str, default = 'dot', choices=['dot', 'tan'])
parser.add_argument('--l_rec', type=str, default = 'mse', choices=['mse', 'ang'])
parser.add_argument('--l_align_w', type=float, default=1.0)
parser.add_argument('--l_cs_w', type=float, default=0.00)
parser.add_argument('--l_cr_w', type=float, default=0.00)
parser.add_argument('--l_mod_w', type=float, default=1.0)
parser.add_argument('--l_adv_w', type=float, default=0.05)
parser.add_argument('--l_orth_w', type=float, default=0.00)#1e-4)
parser.add_argument('--l_rec_w', type=float, default=1.0)
parser.add_argument('--l_swp_w', type=float, default=1.0)

parser.add_argument("--c_opt", type=str, choices=['tt', 'st', 'at', 'none'])
parser.add_argument("--c_m_opt", type=str, default="none", choices=['cp', 'bi', 'bi2', 'ms', 'tma', 'none', "fms"])
parser.add_argument("--c_stoch", action="store_true") #true for existence
parser.add_argument("--c_split", action="store_true") #true for existence
parser.add_argument("--c_ms", type=int, default=8) #true for existence

parser.add_argument("--cls_l", type=int, default = 1) #true for existence

parser.add_argument('--learning_rate', type=float, default=5e-4)
parser.add_argument('--num_epochs', type=int, default=20)
parser.add_argument('--gap_close', type=str, default='none', choices=['mg_s','mg_m','c3', 'i0t_a', 'i0t_p', 'rise', 'mater', 'none'])
parser.add_argument('--data_ratio', type=int, default=100)
args = parser.parse_args()


random.seed(42)
torch.manual_seed(42)
np.random.seed(42)
torch.cuda.manual_seed(42)


src_path = args.src_emb_path
tgt_path = args.tgt_emb_path

dataset = CustomDataset_Representaion(src_path, tgt_path, "train", "shuffle", args.data_ratio)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=2048, shuffle=True)

val_src_path = src_path.replace("train", "test")
val_tgt_path = tgt_path.replace("train", "test")
val_dataset = CustomDataset_Representaion(val_src_path, val_tgt_path, "test")
val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=2048, shuffle=False)

dec = Decomposer(args)
train_decomposer(dec, dataloader, val_dataloader, val_dataset, args)
