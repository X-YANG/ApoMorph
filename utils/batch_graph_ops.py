import torch
from torch_cluster import knn, knn_graph, radius


def empty_edge_index(device):
    return torch.empty((2, 0), dtype=torch.long, device=device)


def _unique_graph_ids(*batches):
    valid = [b for b in batches if b is not None and b.numel() > 0]
    if len(valid) == 0:
        return None
    return torch.unique(torch.cat(valid, dim=0))


def merge_unique_edges(*edge_list, device=None):
    edge_list = [e for e in edge_list if e is not None and e.numel() > 0]
    if len(edge_list) == 0:
        if device is None:
            raise ValueError("device must be provided when all edge lists are empty")
        return empty_edge_index(device)
    return torch.unique(torch.cat(edge_list, dim=1), dim=1)


def knn_graph_per_graph(x, batch, k, loop=False):
    device = x.device
    if x.numel() == 0 or batch.numel() == 0:
        return empty_edge_index(device)

    outs = []
    graph_ids = _unique_graph_ids(batch)
    for g in graph_ids.tolist():
        idx = torch.nonzero(batch == g, as_tuple=False).view(-1)
        n = idx.numel()
        if n == 0:
            continue

        max_k = n if loop else (n - 1)
        k_g = min(int(k), int(max_k))
        if k_g <= 0:
            continue

        e_local = knn_graph(
            x.index_select(0, idx),
            k=k_g,
            loop=loop,
        )
        e_global = torch.stack([
            idx.index_select(0, e_local[0]),
            idx.index_select(0, e_local[1]),
        ], dim=0)
        outs.append(e_global)

    return merge_unique_edges(*outs, device=device)


def knn_bipartite_per_graph(x, y, batch_x, batch_y, k):
    """
    x: database / key set
    y: query set
    return edge_index [2, E], row0 = y_idx, row1 = x_idx
    """
    device = x.device
    if x.numel() == 0 or y.numel() == 0:
        return empty_edge_index(device)

    outs = []
    graph_ids = _unique_graph_ids(batch_x, batch_y)
    for g in graph_ids.tolist():
        x_idx = torch.nonzero(batch_x == g, as_tuple=False).view(-1)
        y_idx = torch.nonzero(batch_y == g, as_tuple=False).view(-1)

        if x_idx.numel() == 0 or y_idx.numel() == 0:
            continue

        k_g = min(int(k), int(x_idx.numel()))
        if k_g <= 0:
            continue

        e_local = knn(
            x=x.index_select(0, x_idx),
            y=y.index_select(0, y_idx),
            k=k_g,
        )
        e_global = torch.stack([
            y_idx.index_select(0, e_local[0]),
            x_idx.index_select(0, e_local[1]),
        ], dim=0)
        outs.append(e_global)

    return merge_unique_edges(*outs, device=device)


def radius_bipartite_per_graph(x, y, batch_x, batch_y, r, max_num_neighbors=64):
    """
    x: database / key set
    y: query set
    return edge_index [2, E], row0 = y_idx, row1 = x_idx
    """
    device = x.device
    if x.numel() == 0 or y.numel() == 0:
        return empty_edge_index(device)

    outs = []
    graph_ids = _unique_graph_ids(batch_x, batch_y)
    for g in graph_ids.tolist():
        x_idx = torch.nonzero(batch_x == g, as_tuple=False).view(-1)
        y_idx = torch.nonzero(batch_y == g, as_tuple=False).view(-1)

        if x_idx.numel() == 0 or y_idx.numel() == 0:
            continue

        e_local = radius(
            x=x.index_select(0, x_idx),
            y=y.index_select(0, y_idx),
            r=r,
            max_num_neighbors=max_num_neighbors,
        )
        if e_local.numel() == 0:
            continue

        e_global = torch.stack([
            y_idx.index_select(0, e_local[0]),
            x_idx.index_select(0, e_local[1]),
        ], dim=0)
        outs.append(e_global)

    return merge_unique_edges(*outs, device=device)

