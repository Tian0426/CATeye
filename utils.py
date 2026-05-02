import torch 
from sklearn.metrics import f1_score
import torch.nn.functional as F

def test(args, x_test, y_test, test_loader, best_model, best_causal_agent, fitlog, device):   
    with torch.no_grad():
        if args.target_date in ['elliptic']:
            res_list = []
            y_label_list = []
            d_label_list = []
            f1_all = []
            for batch_sizes, n_ids, adjs_list, raw_batches in test_loader:
                for domain in range(len(x_test)):
                    batch_size, n_id, adjs, raw_batch = batch_sizes[domain], n_ids[domain], adjs_list[domain], raw_batches[domain]
                    adjs = [adj.to(device) for adj in adjs]  
                    x_raw = x_test[domain][n_id]
                    causal_x, _ = best_causal_agent.feat_aug(x_raw)
                    if args.xc4edgeaug:
                        causal_adjs, _ = best_causal_agent.edge_aug(causal_x, adjs)
                    else:
                        causal_adjs, _ = best_causal_agent.edge_aug(x_raw, adjs)
                    res, _ = best_model(causal_x, causal_adjs)
                    y_label = y_test[domain][raw_batch]
                    res_list.append(res)
                    y_label_list.append(y_label)
                    d_label_list.append(torch.full((batch_size,), domain))
            res_list = torch.cat(res_list, dim=0)
            y_pred = torch.argmax(res_list, dim=1)
            y_label_list = torch.cat(y_label_list, dim=0)
            d_label_list = torch.cat(d_label_list, dim=0)
            y_pred_group = []
            y_label_group = []
            print('-' * 20, 'the test f1_score here', '-' * 20)
            for i in range(1, len(x_test)+1):
                print('Domain', i)
                y_pred_group.append(y_pred[d_label_list==i-1])
                y_label_group.append(y_label_list[d_label_list==i-1])
                if i % 4 == 0 or i == len(x_test):
                    f1 = f1_score(torch.cat(y_label_group, dim=0).detach().clone().cpu(), torch.cat(y_pred_group, dim=0).detach().clone().cpu(), average='binary', pos_label=1)
                    y_pred_group = []
                    y_label_group = []
                    print('f1', round(f1, 4))
                    f1_all.append(f1)
            fitlog.add_best_metric({"dev": {"test f1_score": f1_all}})
            return f1_all

def get_contrast_loss(features, task_labels, domain_labels, temperature=1.0):

    device = features.device
    batch_size = features.shape[0]
    features = F.normalize(features, dim=1)
    similarity_matrix = torch.matmul(features, features.T) / temperature
    # For numerical stability
    logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
    logits = similarity_matrix - logits_max.detach()

    task_labels = task_labels.contiguous().view(-1, 1)
    task_mask = torch.eq(task_labels, task_labels.T).float().to(device)
    task_neg_mask = torch.ne(task_labels, task_labels.T).float().to(device)
    logits_mask = torch.scatter(torch.ones_like(task_mask), 1,
                                torch.arange(batch_size * 1).view(-1, 1).to(device), 0)
    domain_labels = domain_labels.contiguous().view(-1, 1)
    domain_mask = torch.ne(domain_labels, domain_labels.T).float().to(device)
    task_mask = task_mask * logits_mask * domain_mask
    
    # exp_logits = torch.exp(logits) * logits_mask
    # log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
    pos_exp_logits = (torch.exp(logits) * task_mask).sum(1, keepdim=True)
    neg_exp_logits = (torch.exp(logits) * task_neg_mask).sum(1, keepdim=True)
    exp_logits = pos_exp_logits + neg_exp_logits +1e-12
    log_prob = logits - torch.log(exp_logits)

    positive_count = torch.sum(task_mask, dim=1)
    mean_log_prob_pos = (task_mask * log_prob).sum(1)[positive_count != 0] / task_mask.sum(1)[positive_count != 0]

    return  -mean_log_prob_pos.mean()