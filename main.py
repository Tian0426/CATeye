# Import necessary libraries
import argparse
import copy
import time
from load_data import *
from sklearn.metrics import f1_score

import torch
import torch.nn as nn
import torch.nn.functional as F
import fitlog

import torch
from torch_geometric.nn import SAGEConv

from aug_agent import AugAgent_GNN
from utils import get_contrast_loss, test

criterion = nn.NLLLoss()

class SAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels=2):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.output_layer = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, adjs):
        for i, (edge_index, _, size) in enumerate(adjs):
            if i == 0:
                x_target = x[:size[1]]
                x = self.convs[0]((x, x_target), edge_index)
                x = torch.relu(x)
            if i == 1:
                x_target = x[:size[1]]
                x = self.convs[1]((x, x_target), edge_index)
        out = self.output_layer(x)

        return out, x

def entropy_loss(logits: torch.Tensor, reduction: str = 'mean') -> torch.Tensor:

    probs = F.softmax(logits, dim=1)  # shape: (B, C)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)  # shape: (B,)
    
    if reduction == 'mean':
        return entropy.mean()
    elif reduction == 'sum':
        return entropy.sum()
    else:
        return entropy  # shape: (B,)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PyTorch table IO')

    parser.add_argument('--data', default='elliptic', type=str)

    parser.add_argument('--model', default='sage', type=str)
    parser.add_argument("--gpu", type=int, default=0, help="GPU index. Default: -1, using CPU.")
    parser.add_argument('--batch_size', type=int, default=100000)
    parser.add_argument('--gnn_hid', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--sample_size', default=[25, 10], type=list)
    parser.add_argument('--epoch_n', type=int, default=501, help='epoch number')
    parser.add_argument('--patience', type=int, default=50, help='patience number')
    parser.add_argument('--lr', default=1e-3, type=float, help='lr')
    parser.add_argument('--lr_feat', default=1e-3, type=float, help='lr_feat')
    parser.add_argument('--lr_edge', default=1e-3, type=float, help='lr_edge')
    parser.add_argument('--lr_dom', default=1e-3, type=float, help='lr_dom')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay')
    parser.add_argument("--logdir", type=str, default='logdir', help="log directory")
    parser.add_argument('--f_unmask_p', type=float, default=0.5, help='percentage of causal features to unmask')
    parser.add_argument('--e_unmask_p', type=float, default=0.5, help='percentage of causal edges to unmask')
    parser.add_argument("--seed", type=int, default=77)

    parser.add_argument("--xc4edgeaug", type=bool, default=True, help="if using X_c for edge augmentation")
    parser.add_argument("--anneal_iter", type=int, default=50, help="anneal iterations for using X_c for edge augmentation")

    parser.add_argument('--inv_weight', type=float, default=1.0)
    parser.add_argument('--lambda_ent', type=float, default=1.0)
    parser.add_argument('--lambda_pc', type=float, default=1.0)


    args = parser.parse_args()
    print(args)

    setup_seed(args.seed)

    fitlog.set_log_dir(args.logdir)
    fitlog.add_hyper(args)
    fitlog.add_hyper_in_file(__file__)

    device = torch.device('cuda:' + str(args.gpu) if torch.cuda.is_available() else 'cpu')

    start = time.perf_counter()

    x_list, y_list, train_sampler, val_sampler, x_test, y_test, test_loader, data_target = load_data(args, device)

    if args.model == 'sage':
        model = SAGE(data_target.num_features, args.gnn_hid).to(device)

    data = None

    # Initialize augmentation agent
    causal_agent = AugAgent_GNN(args, model, data, num_features=data_target.num_features, feat_temperature=0.2, edge_temperature=0.2, f_unmask_p=args.f_unmask_p, e_unmask_p=args.e_unmask_p, device=device)

    # Different learning rates for different components 
    optimizer = torch.optim.Adam([
        {'params': model.parameters(), 'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': causal_agent.feat_augnet.parameters(), 'lr': args.lr_feat},
        {'params': causal_agent.edge_augnet.parameters(), 'lr': args.lr_edge}
    ], weight_decay=args.weight_decay)

    model.train()
    cnt_wait = 0
    best = 0
    val_acc = 0
    best_t = 0

    for epoch in range(1, args.epoch_n):
        total_loss = 0
        total_task_loss = 0
        total_spur_task_loss = 0
        total_entp_loss = 0
        total_reg_loss = 0
        total_inv_loss = 0
        total_dom_loss = 0
        train_size = 0
        
        for batch_sizes, n_ids, adjs_list, raw_batches in train_sampler:
            print(f"Batch sizes: {batch_sizes}")
            
            all_causal_pred = []
            all_spur_pred1, all_spur_pred2, all_spur_pred3 = [], [], []
            all_causal_features = []
            all_labels = []
            all_domains = []
            reg_loss = 0
            
            for domain in range(len(x_list)):
                batch_size, n_id, adjs, raw_batch = batch_sizes[domain], n_ids[domain], adjs_list[domain], raw_batches[domain]
                
                if batch_size == 0:  
                    continue
                    
                adjs = [adj.to(device) for adj in adjs]
                
                # Get node features for this domain
                x_raw = x_list[domain][n_id]
                y_label = y_list[domain][raw_batch]
                
                # Apply augmentations
                causal_x, spur_x = causal_agent.feat_aug(x_raw)
                if args.xc4edgeaug:
                    if epoch > args.anneal_iter:
                        causal_adjs, spur_adjs = causal_agent.edge_aug(causal_x, adjs)
                    else:
                        causal_adjs, spur_adjs = causal_agent.edge_aug(x_raw, adjs)
                else:
                    causal_adjs, spur_adjs = causal_agent.edge_aug(x_raw, adjs)
                
                # Get predictions for both causal and spurious views
                causal_pred, causal_feat = model(causal_x, causal_adjs)
                spur_pred1, spur_feat1 = model(spur_x, spur_adjs)
                spur_pred2, spur_feat2 = model(causal_x, spur_adjs)
                spur_pred3, spur_feat3 = model(spur_x, causal_adjs)

                reg_loss += causal_agent.get_regularization_loss(x_raw, adjs)
                
                # Store results
                all_causal_pred.append(causal_pred)
                all_spur_pred1.append(spur_pred1)
                all_spur_pred2.append(spur_pred2)
                all_spur_pred3.append(spur_pred3)
                all_causal_features.append(causal_feat)
                all_labels.append(y_label)
                all_domains.append(torch.full((batch_size,), domain, device=device))
            
            if len(all_causal_pred) == 0:  # Skip if no valid batches
                continue
                
            # Concatenate results from all domains
            all_causal_pred = torch.cat(all_causal_pred, dim=0)
            all_spur_pred1 = torch.cat(all_spur_pred1, dim=0)
            all_spur_pred2 = torch.cat(all_spur_pred2, dim=0)
            all_spur_pred3 = torch.cat(all_spur_pred3, dim=0)
            all_causal_features = torch.cat(all_causal_features, dim=0)
            all_labels = torch.cat(all_labels, dim=0)
            all_domains = torch.cat(all_domains, dim=0)
            
            # Task losses
            causal_task_loss_sample = nn.NLLLoss(reduction='none')(torch.log_softmax(all_causal_pred, dim=-1), all_labels)
            spur2_task_loss_sample = nn.NLLLoss(reduction='none')(torch.log_softmax(all_spur_pred2, dim=-1), all_labels)
            assert causal_task_loss_sample.size() == spur2_task_loss_sample.size()

            # invariance loss
            inv_loss = get_contrast_loss(all_causal_features, all_labels, all_domains, temperature=0.1)
            
            # hinge loss
            spu_loss_weight = torch.zeros(spur2_task_loss_sample.size()).to(device)
            spu_loss_weight[spur2_task_loss_sample > causal_task_loss_sample] = 1.0
            spu2_pred_loss = spur2_task_loss_sample.dot(spu_loss_weight) / (sum(spur2_task_loss_sample > causal_task_loss_sample) + 1e-6)
            task_loss = causal_task_loss_sample.mean()
            
            # entropy loss
            spur_entropy_loss = (-1) * (entropy_loss(all_spur_pred1) + entropy_loss(all_spur_pred3)) / 2
            
            
            # Total loss
            lambda_inv = args.inv_weight 
            lambda_ent = args.lambda_ent 
            lambda_pc = args.lambda_pc
            
            total_batch_loss = (task_loss + lambda_pc * spu2_pred_loss +
                                lambda_ent * spur_entropy_loss +
                                lambda_inv * inv_loss)
            
            # Update model and augmentation networks
            optimizer.zero_grad()
            
            total_batch_loss.backward()
            
            optimizer.step()
            
            # Accumulate losses
            batch_size_total = all_causal_pred.size(0)
            total_loss += float(total_batch_loss) * batch_size_total
            total_task_loss += float(task_loss) * batch_size_total
            total_spur_task_loss += float(spu2_pred_loss) * batch_size_total
            total_entp_loss += float(spur_entropy_loss) * batch_size_total
            total_reg_loss += float(reg_loss) * batch_size_total
            total_dom_loss += float(inv_loss) * batch_size_total
            train_size += batch_size_total
            
            torch.cuda.empty_cache()
        
        # Print epoch statistics
        if train_size > 0:
            avg_loss = total_loss / train_size
            avg_task_loss = total_task_loss / train_size
            avg_spur_task_loss = total_spur_task_loss / train_size
            avg_entp_loss = total_entp_loss / train_size
            avg_reg_loss = total_reg_loss / train_size
            avg_inv_loss = total_inv_loss / train_size if total_inv_loss > 0 else 0
            avg_dom_loss = total_dom_loss / train_size
            
            print(f'Epoch {epoch:03d}: '
                f'Total Loss: {avg_loss:.4f}, '
                f'Task Loss: {avg_task_loss:.4f}, '
                f'Spur task Loss: {avg_spur_task_loss:.4f}, '
                f'Entp Loss: {avg_entp_loss:.4f}, '
                f'Reg Loss: {avg_reg_loss:.4f}, '
                f'Inv Loss: {avg_inv_loss:.4f}, '
                f'Dom Loss: {avg_dom_loss:.4f}')
            
            fitlog.add_loss(avg_loss, name="train_total_loss", step=epoch)
            fitlog.add_loss(avg_task_loss, name="train_task_loss", step=epoch)
            fitlog.add_loss(avg_spur_task_loss, name="train_spur_task_loss", step=epoch)
            fitlog.add_loss(avg_entp_loss, name="train_entp_loss", step=epoch)
            fitlog.add_loss(avg_reg_loss, name="train_reg_loss", step=epoch)
            fitlog.add_loss(avg_inv_loss, name="train_inv_loss", step=epoch)
            fitlog.add_loss(avg_dom_loss, name="train_dom_loss", step=epoch)
        
        # Validation (uncomment and modify as needed)
        model.eval()
        with torch.no_grad():
            res_list = []
            y_label_list = []
            for batch_sizes, n_ids, adjs_list, raw_batches in val_sampler:
                for domain in range(len(x_list)):
                    batch_size, n_id, adjs, raw_batch = batch_sizes[domain], n_ids[domain], adjs_list[domain], raw_batches[domain]
                    
                    if batch_size == 0:
                        continue
                        
                    adjs = [adj.to(device) for adj in adjs]
                    x_raw = x_list[domain][n_id]
                    
                    # Use only causal view for validation
                    causal_x, _ = causal_agent.feat_aug(x_raw)
                    if args.xc4edgeaug:
                        causal_adjs, _ = causal_agent.edge_aug(causal_x, adjs)
                    else:
                        causal_adjs, _ = causal_agent.edge_aug(x_raw, adjs)
                    
                    res, _ = model(causal_x, causal_adjs)
                    y_label = y_list[domain][raw_batch]
                    res_list.append(res)
                    y_label_list.append(y_label)
                    
            if len(res_list) > 0:
                res_list = torch.cat(res_list, dim=0)
                y_pred = torch.argmax(res_list, dim=1)
                y_label_list = torch.cat(y_label_list, dim=0)
                val_acc = f1_score(y_label_list.detach().cpu(), y_pred.detach().cpu())

                if val_acc > best:
                    print(f'Epoch: {epoch:03d}, best_f1_score: {best:.4f} ----->  val_f1_score: {val_acc:.4f}')
                    best = val_acc
                    fitlog.add_best_metric({"dev": {"best val_f1_score": best}})
                    best_t = epoch
                    cnt_wait = 0
                    best_model = copy.deepcopy(model)
                    best_causal_agent = copy.deepcopy(causal_agent)
                else:
                    cnt_wait += 1
                    
                if cnt_wait == args.patience:
                    print('Early stopping!')
                    break

    print('Loading best model for testing...')
    if val_acc == 0:
        best_model = model
        best_causal_agent = causal_agent

    best_model.eval()
    best_causal_agent.eval()

    test_f1 = test(args, x_test, y_test, test_loader, best_model, best_causal_agent, fitlog, device)