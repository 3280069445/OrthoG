from scipy import stats
import torch
from tqdm import tqdm
from OrthoG.model import OrthoG
from OrthoG.layer import SAGEConv_Decoder, SAGEConv_Encoder
import torch.nn.functional as F
import numpy as np

def laplacian_regularization(x, edge_index, edge_weight=None):
    row, col = edge_index
    diff = x[row] - x[col]
    diff_sq = (diff ** 2).sum(dim=1)

    if edge_weight is not None:
        loss = (diff_sq * edge_weight).sum() / edge_weight.sum()
    else:
        loss = diff_sq.mean()
    return loss

def mmd_rbf(x, y, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    total = torch.cat([x, y], dim=0)
    total0 = total.unsqueeze(0)
    total1 = total.unsqueeze(1)
    L2 = ((total0 - total1) ** 2).sum(2)
    if fix_sigma is None:
        bandwidth = torch.sum(L2.detach()) / (x.shape[0] ** 2 - x.shape[0])
    else:
        bandwidth = fix_sigma
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2 / bw) for bw in bandwidth_list]
    matrices = sum(kernel_val)
    xx = matrices[:x.shape[0], :x.shape[0]]
    yy = matrices[x.shape[0]:, x.shape[0]:]
    xy = matrices[:x.shape[0], x.shape[0]:]
    return xx.mean() + yy.mean() - 2 * xy.mean()

def target_distribution(q):
    weight = q ** 2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()

def train_OrthoG(
        features,
        edges,
        weights=[1.0, 1.0],
        emb_dim=64,
        n_epochs=500,
        lr=0.0001,
        weight_decay=1e-5,
        device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
        window_size=20,
        slope=0.0001,
        Conv_Encoder=SAGEConv_Encoder,
        Conv_Decoder=SAGEConv_Decoder,
        margin=0.5,
        return_loss=False,
        print_every=10,
        fusion='concat',
        use_mmd=True,
        mmd_weight=0.1,
        mmd_sample_ratio=0.3,
        mmd_kernel_num=3,
        mmd_sample_threshold=800,
        laplacian_alpha=0,
        laplacian_edge_weight=None,
        use_dec=False,
        dec_weight=0.1,
        n_clusters=None,
        dec_start_epoch=50,
        dec_update_interval=10,
        dec_seed=2027
):
    if use_dec and n_clusters is None:
        raise ValueError("n_clusters must be set when use_dec=True")

    hidden_dims = [x.shape[1] for x in features] + [emb_dim]
    model = OrthoG(
        hidden_dims=hidden_dims,
        device=device,
        fusion=fusion,
        Conv_Encoder=Conv_Encoder,
        Conv_Decoder=Conv_Decoder,
        n_clusters=n_clusters if use_dec else None
    )

    features = [x.to(device) for x in features]
    edges = [edge.to(device) for edge in edges]
    if laplacian_edge_weight is not None:
        laplacian_edge_weight = laplacian_edge_weight.to(device)

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    triplet_loss_fn = torch.nn.TripletMarginLoss(margin=margin, p=2, reduction='mean')

    rec_weight, orth_weight = weights[0], weights[1]
    loss_list = []
    p_target = None

    pbar = tqdm(range(1, n_epochs + 1), desc="Training")
    for epoch in pbar:
        model.train()
        optimizer.zero_grad()

        z_shared_final, z_priv_list, z_shared_list, x_rec_list = model(features, edges)

        rec_loss = 0
        for i, (feature, x_rec) in enumerate(zip(features, x_rec_list)):
            rec_loss += F.mse_loss(feature, x_rec)

        orth_loss = 0
        for z_priv, z_shared in zip(z_priv_list, z_shared_list):
            orth_loss += model.dynamic_orthogonal_loss(z_priv, z_shared, epoch, n_epochs, alignment_score=None)

        mmd_loss = 0
        if use_mmd and len(z_shared_list) > 1:
            stacked = torch.stack(z_shared_list, dim=0)
            mean_shared = stacked.mean(dim=0)
            for z_shared in z_shared_list:
                n = z_shared.size(0)
                if n > mmd_sample_threshold:
                    idx = torch.randperm(n, device=device)[:int(n * mmd_sample_ratio)]
                    z_sub = z_shared[idx]
                    mean_sub = mean_shared[idx]
                    mmd_loss += mmd_rbf(z_sub, mean_sub, kernel_num=mmd_kernel_num)
                else:
                    mmd_loss += mmd_rbf(z_shared, mean_shared, kernel_num=mmd_kernel_num)
            mmd_loss = mmd_loss / len(z_shared_list)

        loss = rec_weight * rec_loss + orth_weight * orth_loss
        if use_mmd:
            loss += mmd_weight * mmd_loss

        if laplacian_alpha != 0:
            lap_loss = laplacian_regularization(z_shared_final, edges[0], laplacian_edge_weight)
            loss += laplacian_alpha * lap_loss
        else:
            lap_loss = torch.tensor(0.0, device=device)

        dec_loss = torch.tensor(0.0, device=device)
        if use_dec and epoch >= dec_start_epoch:
            if epoch == dec_start_epoch or epoch % dec_update_interval == 0:
                with torch.no_grad():
                    q = model.get_cluster_q(z_shared_final.detach())
                    p_target = target_distribution(q).detach()

                if epoch == dec_start_epoch:
                    from sklearn.cluster import KMeans
                    z_np = z_shared_final.detach().cpu().numpy()
                    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=dec_seed)
                    kmeans.fit(z_np)
                    model.cluster_centers.data = torch.tensor(
                        kmeans.cluster_centers_, device=device, dtype=torch.float32
                    )
                    with torch.no_grad():
                        q = model.get_cluster_q(z_shared_final.detach())
                        p_target = target_distribution(q).detach()

            q = model.get_cluster_q(z_shared_final)
            # dec_loss = F.kl_div(q.log(), p_target, reduction='batchmean')
            dec_loss = F.kl_div(q.log(), p_target)
            loss += dec_weight * dec_loss

        loss.backward()
        optimizer.step()

        loss_list.append((
            loss.item(),
            rec_loss.item(),
            orth_loss.item(),
            mmd_loss.item() if use_mmd else 0.0,
            lap_loss.item() if laplacian_alpha != 0 else 0.0,
            dec_loss.item() if use_dec else 0.0
        ))

        postfix_dict = {
            'Loss': f'{loss.item():.4f}',
            'Rec': f'{rec_loss.item():.4f}',
            'Orth': f'{orth_loss.item():.4f}',
            'MMD': f'{mmd_loss.item():.4f}' if use_mmd else 'off'
        }
        if laplacian_alpha != 0:
            postfix_dict['Lap'] = f'{lap_loss.item():.4f}'
        if use_dec:
            postfix_dict['DEC'] = f'{dec_loss.item():.4f}'
        pbar.set_postfix(postfix_dict)

        if epoch % print_every == 0:
            log_msg = (f"Epoch {epoch:4d} | Total: {loss.item():.6f} | Rec: {rec_loss.item():.6f} | "
                       f"MMD: {mmd_loss.item():.6f}" if use_mmd else f"MMD: off")
            if laplacian_alpha != 0:
                log_msg += f" | Lap: {lap_loss.item():.6f}"
            if use_dec and epoch >= dec_start_epoch:
                log_msg += f" | DEC: {dec_loss.item():.6f}"
            tqdm.write(log_msg)

        # if epoch > window_size and epoch % 10 == 0:
        #     x_axis = np.arange(window_size)
        #     rec_slope = stats.linregress(x_axis, [l[1] for l in loss_list[-window_size:]])[0]
        #     tri_slope = stats.linregress(x_axis, [l[2] for l in loss_list[-window_size:]])[0]
        #     if abs(rec_slope) < slope or abs(tri_slope) < slope:

    return model if not return_loss else (model, loss_list)