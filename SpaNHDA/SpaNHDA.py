import gc
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import anndata as ad
import jax
from .model import GATAutoEncoder
from uopt.problems.space import AlignmentProblem
from scipy import sparse
from torch import nn
from tqdm import tqdm
from utils import utils


class SpaNHDA:
    """Train SpaNHDA on full-gene spatial omics and H&E features.

    The model combines graph reconstruction, within-section cross-modal
    alignment, and low-rank optimal transport (OT). Training updates the
    supplied AnnData object in place.

    Parameters
    ----------
    hidden_dims : tuple of int, default=(512, 32)
        Hidden and latent dimensions of each graph autoencoder.
    pre_epoch : int, default=300
        Number of warm-up epochs.
    total_epoch : int, default=500
        Total number of epochs, including warm-up.
    beta : float, default=0.1
        Value passed to the OT solver as ``alpha``.
    alpha1, alpha2 : float, default=1.0
        Source and target marginal relaxation parameters, respectively.
    epsilon : float, default=1e-3
        OT regularization parameter.
    rank : int, default=150
        Rank of the transport factorization.
    cost_matrix_rank : int, default=150
        Rank used for the OT cost-matrix approximation.
    contrastive_weight : float, default=1.0
        Weight of the within-section contrastive loss.
    mapping_weight : float, default=0.5
        Weight applied to each OT soft-target loss.
    ot_update_interval : int, default=100
        Number of joint-training epochs between OT updates.
    spatial_sigma_scale : float, default=2.0
        Multiplier for the median nonzero spatial graph edge length.
    context_weights : tuple of float, default=(1.0, 0.3, 0.1)
        Weights for node-level, one-step, and two-step graph representations.
    contrastive_temperature : float, default=0.1
        Temperature used to scale similarity logits.
    contrastive_batch_size : int, default=1024
        Number of anchors per batch in exact contrastive mode.
    contrastive_exact_threshold : int, default=10000
        Maximum source-section node count for exact contrastiv mode.
    contrastive_candidate_k : int, default=128
        Number of spatial candidates per node in sparse contrastiv mode.
    contrastive_anchor_batch_size : int, default=2048
        Maximum number of sampled anchors in sparse contrastiv mode.
    offload_during_ot : bool, default=True
        Temporarily move input tensors to the CPU during OT solving on CUDA.

    Attributes
    ----------
    params : dict
        Configuration passed to the internal training method.
    adata_ : anndata.AnnData or None
        Combined data supplied to ``train``.
    couplings_ : list of dict or None
        Latest cross-section and source cross-modal transport factors.
        Remains None when joint training is skipped.
    refiner_ : torch.nn.Module or None
        Optional graph autoencoder trained within ``predict``.
    raw_prediction_, prediction_ : numpy.ndarray or None
        Raw OT predictions and final target expression, respectively.
    """

    def __init__(
        self, hidden_dims=(512, 32), pre_epoch=300, total_epoch=500,
        beta=0.1, alpha1=1.0, alpha2=1.0, epsilon=1e-3,
        rank=150, cost_matrix_rank=150, contrastive_weight=1.0, mapping_weight=0.5,
        ot_update_interval=50, spatial_sigma_scale=2.0,
        context_weights=(1.0, 0.10, 0.02), contrastive_temperature=0.1,
        contrastive_batch_size=1024, contrastive_exact_threshold=10000,
        contrastive_candidate_k=128, contrastive_anchor_batch_size=2048,
        offload_during_ot=True,
    ):
        # Store the training configuration for the internal training method
        self.params = dict(
            hidden_dims=hidden_dims, pre_epoch=pre_epoch, total_epoch=total_epoch,
            beta=beta, alpha1=alpha1, alpha2=alpha2, epsilon=epsilon,
            rank=rank, cost_matrix_rank=cost_matrix_rank,
            contrastive_weight=contrastive_weight, mapping_weight=mapping_weight,
            ot_update_interval=ot_update_interval,
            spatial_sigma_scale=spatial_sigma_scale, context_weights=context_weights,
            contrastive_temperature=contrastive_temperature,
            contrastive_batch_size=contrastive_batch_size, contrastive_exact_threshold=contrastive_exact_threshold,
            contrastive_candidate_k=contrastive_candidate_k,
            contrastive_anchor_batch_size=contrastive_anchor_batch_size,
            offload_during_ot=offload_during_ot,
        )
        self.adata_ = None
        self.couplings_ = None
        self.refiner_ = None
        self.raw_prediction_ = None
        self.prediction_ = None

    def sparse_contrastive_loss(self,
        z_he, z_omics, neighbor_indices, spatial_log_kernel,
        anchor_batch_size=1024, temperature=0.1,
    ):
        cell_count = z_he.shape[0]
        sample_size = min(max(int(anchor_batch_size), 1), cell_count)
        anchor_cpu = (torch.arange(cell_count, dtype=torch.long) if sample_size == cell_count
                      else torch.randperm(cell_count, device="cpu")[:sample_size])
        device = z_he.device
        anchors = anchor_cpu.to(device=device, non_blocking=True)
        candidates = neighbor_indices[anchor_cpu].to(device=device, non_blocking=True)
        log_kernel = spatial_log_kernel[anchor_cpu].to(
            device=device, dtype=z_he.dtype, non_blocking=True
        )
        z_he, z_omics = F.normalize(z_he, dim=1), F.normalize(z_omics, dim=1)
        he_anchors, omics_anchors = z_he[anchors], z_omics[anchors]
        he_candidates, omics_candidates = z_he[candidates], z_omics[candidates]
        with torch.no_grad():
            semantic_score = (
                torch.einsum("bd,bkd->bk", he_anchors, he_candidates)
                + torch.einsum("bd,bkd->bk", omics_anchors, omics_candidates)
            ) / (2.0 * temperature)
            target = F.softmax(semantic_score + log_kernel, dim=1)

        forward_logits = torch.einsum("bd,bkd->bk", he_anchors, omics_candidates) / temperature
        reverse_logits = torch.einsum("bd,bkd->bk", omics_anchors, he_candidates) / temperature
        forward_loss = -(target * F.log_softmax(forward_logits, dim=1)).sum(dim=1).mean()
        reverse_loss = -(target * F.log_softmax(reverse_logits, dim=1)).sum(dim=1).mean()
        return 0.5 * (forward_loss + reverse_loss)

    def exact_contrastive_loss(self, z_he, z_omics, coords, spatial_sigma, batch_size=128, temperature=0.1):
        cell_count = z_he.shape[0]
        batch_size = min(max(int(batch_size), 1), cell_count)
        z_he, z_omics = F.normalize(z_he, dim=1), F.normalize(z_omics, dim=1)
        sigma_square = spatial_sigma.square().clamp_min(1e-12)
        with torch.no_grad():

            # Compute logsumexp normalizers for numerically stable soft-target construction
            normalizer = torch.empty(cell_count, dtype=z_he.dtype, device=z_he.device)
            for start in range(0, cell_count, batch_size):
                stop = min(start + batch_size, cell_count)
                semantic = (z_he[start:stop] @ z_he.T + z_omics[start:stop] @ z_omics.T) / (
                    2.0 * temperature
                )
                spatial = -torch.cdist(coords[start:stop], coords).square() / (2.0 * sigma_square)
                normalizer[start:stop] = torch.logsumexp(semantic + spatial, dim=1)

        # Accumulate HE-to-omics soft-target cross-entropy over all anchor batches
        forward_sum = z_he.new_zeros(())
        for start in range(0, cell_count, batch_size):
            stop = min(start + batch_size, cell_count)
            with torch.no_grad():
                semantic = (z_he[start:stop] @ z_he.T + z_omics[start:stop] @ z_omics.T) / (
                    2.0 * temperature
                )
                spatial = -torch.cdist(coords[start:stop], coords).square() / (2.0 * sigma_square)
                target = torch.exp(semantic + spatial - normalizer[start:stop, None])
            logits = z_he[start:stop] @ z_omics.T / temperature
            forward_sum = forward_sum - (target * F.log_softmax(logits, dim=1)).sum()

        # Transpose and row-normalize the forward targets to supervise the reverse direction
        reverse_sum = z_he.new_zeros(())
        for start in range(0, cell_count, batch_size):
            stop = min(start + batch_size, cell_count)
            with torch.no_grad():
                semantic = (z_he @ z_he[start:stop].T + z_omics @ z_omics[start:stop].T) / (
                    2.0 * temperature
                )
                spatial = -torch.cdist(coords, coords[start:stop]).square() / (2.0 * sigma_square)
                target = torch.exp(semantic + spatial - normalizer[:, None]).T
                target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            logits = z_omics[start:stop] @ z_he.T / temperature
            reverse_sum = reverse_sum - (target * F.log_softmax(logits, dim=1)).sum()
        return 0.5 * (forward_sum + reverse_sum) / cell_count

    # Recover only sampled rows of the transport matrix P = q @ diag(1 / g) @ r.T
    def low_rank_mapping_loss(self, z_source, z_target, coupling, anchor_batch_size=1024, temperature=0.1):

        q_cpu, r_cpu, g_cpu = torch.as_tensor(coupling["q"]), torch.as_tensor(coupling["r"]), torch.as_tensor(coupling["g"])

        # Sample anchors independently on each side while retaining all opposite-side candidates.
        source_count, target_count = z_source.shape[0], z_target.shape[0]
        source_size = min(max(int(anchor_batch_size), 1), source_count)
        target_size = min(max(int(anchor_batch_size), 1), target_count)
        source_cpu = (torch.arange(source_count, dtype=torch.long) if source_size == source_count
                      else torch.randperm(source_count, device="cpu")[:source_size])
        target_cpu = (torch.arange(target_count, dtype=torch.long) if target_size == target_count
                      else torch.randperm(target_count, device="cpu")[:target_size])
        device, dtype = z_source.device, z_source.dtype
        source_indices = source_cpu.to(device=device, non_blocking=True)
        target_indices = target_cpu.to(device=device, non_blocking=True)
        with torch.no_grad():
            q = q_cpu.to(device=device, dtype=dtype, non_blocking=True)
            r = r_cpu.to(device=device, dtype=dtype, non_blocking=True)
            g = g_cpu.to(device=device, dtype=dtype, non_blocking=True).clamp_min(1e-12)

            # Recover and row-normalize transport probabilities from source anchors to all target nodes
            forward_target = ((q[source_indices] / g[None, :]) @ r.T).clamp_min(0.0)
            forward_target = forward_target / forward_target.sum(dim=1, keepdim=True).clamp_min(1e-12)

            # Recover and row-normalize transport probabilities from target anchors to all source nodes
            reverse_target = ((r[target_indices] / g[None, :]) @ q.T).clamp_min(0.0)
            reverse_target = reverse_target / reverse_target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            del q, r, g

        z_source, z_target = F.normalize(z_source, dim=1), F.normalize(z_target, dim=1)

        forward_logits = z_source[source_indices] @ z_target.T / temperature
        reverse_logits = z_target[target_indices] @ z_source.T / temperature
        forward_loss = -(forward_target * F.log_softmax(forward_logits, dim=1)).sum(dim=1).mean()
        reverse_loss = -(reverse_target * F.log_softmax(reverse_logits, dim=1)).sum(dim=1).mean()
        return 0.5 * (forward_loss + reverse_loss)

    # Using low rank for ot
    def solve_low_rank_coupling(self,
        data, batch_key, beta, alpha1, alpha2, epsilon, rank, cost_matrix_rank
    ):
        problem = AlignmentProblem(adata=data)
        problem = problem.prepare(batch_key=batch_key, joint_attr="latent")
        problem = problem.solve(
            alpha=beta, tau_a=alpha1, tau_b=alpha2, epsilon=epsilon,
            rank=rank, cost_matrix_rank=cost_matrix_rank,
        )
        # Select the first solution; the input must define the intended pair of batches
        key = list(problem.solutions)[0]
        answer = problem.solutions[key]._output
        q = np.asarray(answer.q, dtype=np.float32)
        r = np.asarray(answer.r, dtype=np.float32)
        g = np.asarray(answer.g, dtype=np.float32)
        coupling = {
            "format": "low_rank", "q": q, "r": r, "g": g,
            "shape": (q.shape[0], r.shape[0]),
            "source_names": np.asarray(problem.problems[key].adata_src.obs_names),
            "target_names": np.asarray(problem.problems[key].adata_tgt.obs_names),
        }
        del answer, problem
        gc.collect()
        return coupling

    def fit(self,
        adata, adata_list, section_ids=None, batch_key="slice_name",
        hidden_dims=(512, 32), pre_epoch=300, total_epoch=500,
        beta=0.1, alpha1=1.0, alpha2=1.0, epsilon=1e-3,
        rank=150, cost_matrix_rank=150, contrastive_weight=1.0, mapping_weight=0.5,
        ot_update_interval=100, spatial_sigma_scale=2.0,
        context_weights=(1.0, 0.3, 0.1), contrastive_temperature=0.1,
        contrastive_batch_size=1024, contrastive_exact_threshold=10000,
        contrastive_candidate_k=128, contrastive_anchor_batch_size=2048,
        offload_during_ot=True,
    ):

        device = "cuda" if torch.cuda.is_available() else "cpu"
        np.random.seed(42)
        torch.manual_seed(40)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(40)
        labels = list(adata.obs[batch_key].unique()) if section_ids is None else list(section_ids)

        # Load both graphs and HE inputs
        edge1 = utils.edge_index_tensor(adata_list[0], device)
        edge2 = utils.edge_index_tensor(adata_list[1], device)
        he1 = utils.float_tensor(adata_list[0].obsm["he"], device)
        he2 = utils.float_tensor(adata_list[1].obsm["he"], device)
        omics1 = utils.float_tensor(adata_list[0].X, device)
        coords1 = utils.float_tensor(adata_list[0].obsm["spatial"], device)

        # Initialize the he graph autoencoder and omics graph autoencoder
        he_model = GATAutoEncoder(hidden_dims=[he1.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        omics_model = GATAutoEncoder(hidden_dims=[omics1.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        model = nn.ModuleList([he_model, omics_model])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        sigma1 = utils.edge_length_scale(coords1, edge1, spatial_sigma_scale)
        candidates1 = (utils.spatial_knn_candidates(
            adata_list[0].obsm["spatial"], sigma1, contrastive_candidate_k
        ) if he1.shape[0] > contrastive_exact_threshold else None)
        print(
            "Source cross-modal contrastive mode: "
            f"{labels[0]}={'exact' if candidates1 is None else 'KNN-sparse'}"
        )
        he_omics1 = utils.transport_data(adata_list[0], f"{labels[0]}_he", f"{labels[0]}_omic", batch_key)

        # Return raw embeddings at indices 0:3, multiscale embeddings at 3:6, and reconstructions at 6:9
        def encode_modalities():
            raw_he1, output_he1 = he_model(he1, edge1)
            raw_he2, output_he2 = he_model(he2, edge2)
            raw_omics1, output_omics1 = omics_model(omics1, edge1)
            return (
                raw_he1, raw_he2, raw_omics1,
                utils.multiscale_latent(raw_he1, edge1, context_weights),
                utils.multiscale_latent(raw_he2, edge2, context_weights),
                utils.multiscale_latent(raw_omics1, edge1, context_weights),
                output_he1, output_he2, output_omics1,
            )

        def contrastive_loss(latent_he, latent_omics, coords, sigma, candidates):
            if candidates is None:
                return self.exact_contrastive_loss(
                    latent_he, latent_omics, coords, sigma,
                    batch_size=contrastive_batch_size, temperature=contrastive_temperature,
                )
            return self.sparse_contrastive_loss(
                latent_he, latent_omics, candidates[0], candidates[1],
                anchor_batch_size=contrastive_anchor_batch_size,
                temperature=contrastive_temperature,
            )

        def reconstruction_loss(outputs):
            return (
                F.mse_loss(outputs[0], he1) + F.mse_loss(outputs[1], he2)
                + F.mse_loss(outputs[2], omics1)
            )

        model.train()
        # Warm-up objective: L_recon + L_cross
        warmup = tqdm(range(pre_epoch), desc="warm-up")
        for epoch in warmup:
            optimizer.zero_grad(set_to_none=True)
            encoded = encode_modalities()

            # calculating recon loss
            reconstruction = reconstruction_loss(encoded[6:9])
            reconstruction_value = reconstruction.item()
            reconstruction.backward(retain_graph=True)
            del reconstruction

            # caculating contrastive loss
            contrastive = contrastive_loss(encoded[3], encoded[5], coords1, sigma1, candidates1)
            contrastive_value = contrastive.item()
            (contrastive_weight * contrastive).backward()
            del contrastive, encoded

            torch.nn.utils.clip_grad_value_(model.parameters(), 5.0)
            optimizer.step()
            warmup.set_description(
                f"warm-up recon loss={reconstruction_value:.3f} "
                f"contrastive loss={contrastive_value:.3f}"
            )

        couplings = None
        training = tqdm(range(pre_epoch, total_epoch))

        # caculating mapping loss through low rank
        for epoch in training:
            if (epoch - pre_epoch) % ot_update_interval == 0:
                print(f"Update low-rank mapping loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                couplings = None
                model.eval()
                with torch.no_grad():
                    encoded = encode_modalities()

                    # Get data after encoded
                    latent_he1 = encoded[3].detach().cpu().numpy()
                    latent_he2 = encoded[4].detach().cpu().numpy()
                    latent_omics1 = encoded[5].detach().cpu().numpy()
                    adata.obsm["latent"] = np.concatenate([latent_he1, latent_he2])
                    he_omics1.obsm["latent"] = np.concatenate([latent_he1, latent_omics1])
                del encoded

                # Offload input tensors during OT solving
                if offload_during_ot and device == "cuda":
                    he1, he2 = he1.cpu(), he2.cpu()
                    omics1 = omics1.cpu()
                    coords1 = coords1.cpu()
                    edge1, edge2 = edge1.cpu(), edge2.cpu()
                    sigma1 = sigma1.cpu()
                if device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                # Solve cross-section he transport and source-section he-to-omics transport
                coupling_he = self.solve_low_rank_coupling(
                    adata, batch_key, beta, alpha1, alpha2, epsilon, rank, cost_matrix_rank
                )
                coupling_omics1 = self.solve_low_rank_coupling(
                    he_omics1, batch_key, beta, alpha1, alpha2, epsilon, rank, cost_matrix_rank
                )
                couplings = [coupling_he, coupling_omics1]
                del coupling_he, coupling_omics1

                # restore offloaded input tensors to the training device after OT solving
                if offload_during_ot and device == "cuda":
                    he1, he2 = he1.to(device), he2.to(device)
                    omics1 = omics1.to(device)
                    coords1 = coords1.to(device)
                    edge1, edge2 = edge1.to(device), edge2.to(device)
                    sigma1 = sigma1.to(device)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            encoded = encode_modalities()

            # recomputing reconstruction loss
            reconstruction = reconstruction_loss(encoded[6:9])
            reconstruction_value = reconstruction.item()
            reconstruction.backward(retain_graph=True)
            del reconstruction

            # recomputing contrastive loss
            contrastive = contrastive_loss(encoded[3], encoded[5], coords1, sigma1, candidates1)
            contrastive_value = contrastive.item()
            (contrastive_weight * contrastive).backward(retain_graph=True)
            del contrastive

            # calculating mapping loss
            ot_pairs = ((encoded[3], encoded[4], couplings[0]), (encoded[3], encoded[5], couplings[1]))
            mapping_value = 0.0
            for pair_index, (source, target, coupling) in enumerate(ot_pairs):
                ot_component = self.low_rank_mapping_loss(source, target, coupling, temperature=contrastive_temperature)
                mapping_value += ot_component.item()
                (mapping_weight * ot_component).backward(retain_graph=pair_index < 1)
                del ot_component
            del source, target, coupling, ot_pairs, encoded

            # Clip the global parameter gradient norm to 5 during joint training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # reconstruction loss + contrastive loss + mapping loss
            total_value = (
                reconstruction_value + contrastive_weight * contrastive_value
                + mapping_weight * mapping_value
            )
            training.set_description(
                f"Epoch {epoch}, loss={total_value:.3f}, recon loss={reconstruction_value:.3f}, "
                f"contrastive loss={contrastive_value:.3f}, mapping={mapping_value:.3f}"
            )

        if device == "cuda":
            torch.cuda.empty_cache()
        return couplings

    def train(self, adata, adata_list, section_ids=None, batch_key="slice_name"):
        """Train alignment using the instance configuration and return OT factors.

        Parameters
        ----------
        adata : anndata.AnnData
            Combined observations in source-then-target order.
        adata_list : sequence of anndata.AnnData
            Source and target sections used for alignment training.
        section_ids : sequence of str or None, default=None
            Source and target labels. Infer from batch_key if omitted.
        batch_key : str, default="slice_name"
            Observation column identifying sections.

        Returns
        -------
        couplings : list of dict
            Cross-section and source cross-modal transport factors, also
            stored in couplings_. Save these before calling predict if needed.
        """
        couplings = self.fit(
            adata=adata, adata_list=adata_list, section_ids=section_ids,
            batch_key=batch_key, **self.params,
        )
        self.adata_ = adata
        self.couplings_ = couplings
        return couplings

    def predict(
        self, adata_list, couplings, device=None,
        diffusion_eta=0.7, diffusion_steps=1,
        use_gat_refiner=False, gat_weight=0.3,
        refiner_hidden_dims=(256, 32), refiner_epochs=200,
    ):
        """Predict target expression using explicitly supplied OT factors.

        Parameters
        ----------
        adata_list : sequence of anndata.AnnData
            Source and target sections. Source expression is stored in X;
            graphs are stored in uns["adj"] and uns["edge_index"].
        couplings : sequence of dict
            Cross-section and source cross-modal factors returned by train
            or loaded from a checkpoint. Alignment training is never run here.
        device : str or torch.device or None, default=None
            Device for mapping and optional GAT reconstruction. Select CUDA
            when available, otherwise CPU, if omitted.
        diffusion_eta : float, default=0.7
            Neighbor contribution to diffusion with restart to raw predictions.
        diffusion_steps : int, default=1
            Number of diffusion steps; zero disables diffusion.
        use_gat_refiner : bool, default=False
            Train an optional source-expression GAT refiner during prediction.
        gat_weight : float, default=0.3
            Weight of GAT reconstruction in the final blend.
        refiner_hidden_dims : tuple of int, default=(256, 32)
            Hidden and latent dimensions of the optional refiner.
        refiner_epochs : int, default=200
            Number of optional refiner training epochs.

        Returns
        -------
        prediction : numpy.ndarray
            Target expression in source-gene order, also stored in prediction_.
            Raw OT predictions are stored in raw_prediction_.
        """
        source, target = adata_list
        device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        self.couplings_ = couplings
        self.refiner_ = None

        # Propagate source omics -> source HE -> target HE using low-rank
        expression = source.X.toarray() if hasattr(source.X, "toarray") else source.X
        mapped = torch.as_tensor(expression, dtype=torch.float32, device=device)
        with torch.no_grad():
            for transport, reverse in ((couplings[1], False), (couplings[0], True)):
                q = torch.as_tensor(transport["q"], dtype=torch.float32, device=device)
                r = torch.as_tensor(transport["r"], dtype=torch.float32, device=device)
                g = torch.as_tensor(transport["g"], dtype=torch.float32, device=device).reshape(-1).clamp_min(1e-12)
                left, right = (r, q) if reverse else (q, r)
                mapped = left @ ((right.T @ mapped) / g[:, None])
                row_mass = left @ (right.sum(dim=0) / g)
                mapped = mapped / row_mass[:, None].clamp_min(1e-12)
            raw = mapped.cpu().numpy()
        self.raw_prediction_ = raw

        # Diffuse on the target graph, restarting from raw expression at each step
        prediction = raw.copy()
        if diffusion_steps > 0:
            graph = sparse.csr_matrix(target.uns["adj"], dtype=np.float32, copy=True)
            graph.setdiag(0)
            graph.eliminate_zeros()
            degree = np.asarray(graph.sum(axis=1)).ravel()
            inverse_degree = np.zeros_like(degree)
            np.divide(1.0, degree, out=inverse_degree, where=degree > 0)
            transition = sparse.diags(inverse_degree) @ graph
            for _ in range(diffusion_steps):
                prediction = (1.0 - diffusion_eta) * raw + diffusion_eta * transition.dot(prediction)
                prediction[degree == 0] = raw[degree == 0]

        # Preserve the current unmasked source-expression reconstruction objective
        if use_gat_refiner:
            x, edges = utils.refiner_tensors(source.X, source.uns["edge_index"], device)
            x = x.detach()
            model = GATAutoEncoder([x.shape[1], *refiner_hidden_dims]).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            model.train()
            epoch_iter = tqdm(range(refiner_epochs), desc="Train GAT refiner")
            for _ in epoch_iter:
                optimizer.zero_grad()
                _, reconstructed = model(x, edges)
                loss = F.mse_loss(reconstructed, x)
                loss.backward()
                optimizer.step()
                epoch_iter.set_postfix(loss=f"{loss.item():.4f}")
            model.eval()
            self.refiner_ = model
            x_target, edges_target = utils.refiner_tensors(raw, target.uns["edge_index"], device)
            with torch.no_grad():
                _, refined = model(x_target, edges_target)
            prediction = (1.0 - gat_weight) * prediction + gat_weight * refined.cpu().numpy()

        self.prediction_ = prediction
        return prediction


class SpaNHDASimple:

    def __init__(
        self,
        hidden_dims=(512, 32),
        pre_epoch=300,
        total_epoch=500,
        beta=0.1,
        alpha1=1,
        alpha2=1,
        epsilon=0.001,
        contrastive_weight=1.0,
        mapping_weight=0.5,
        ot_update_interval=50,
        spatial_sigma_scale=2.0,
        context_weights=(1.0, 0.5, 0.1),
        contrastive_temperature=0.1,
        iter_comb=((0, 1),),
    ):
        self.params = dict(
            hidden_dims=hidden_dims,
            pre_epoch=pre_epoch,
            total_epoch=total_epoch,
            beta=beta,
            alpha1=alpha1,
            alpha2=alpha2,
            epsilon=epsilon,
            contrastive_weight=contrastive_weight,
            mapping_weight=mapping_weight,
            ot_update_interval=ot_update_interval,
            spatial_sigma_scale=spatial_sigma_scale,
            context_weights=context_weights,
            contrastive_temperature=contrastive_temperature,
            iter_comb=iter_comb,
        )
        self.adata_ = None
        self.couplings_ = None
        self.raw_prediction_ = None
        self.prediction_ = None
        self.refiners_ = None

    def train(self, adata, adata_list, section_ids=None, batch_key='slice_name'):
        """Train the original two-panel algorithm and return its dense pis.

        Parameters
        ----------
        adata : anndata.AnnData
            Outer-concatenated sections in source-then-target order. As in the
            reference, the OT batch column is named slice_name.
        adata_list : sequence of anndata.AnnData
            Two sections with X, obsm["he"], obsm["spatial"], and uns["edge_index"].
        section_ids : sequence of str or None, default=None
            Section labels; the reference derives their order from adata.
        batch_key : str, default="slice_name"
            Batch column used when constructing the modality datasets.

        Returns
        -------
        pis : list of numpy.ndarray
            Cross-section HE, section-1 HE-to-omics, and section-2 HE-to-omics
            couplings. Preserve the original leading pair dimension (1, n, m).
            These arrays can be saved immediately with pickle.
        """
        pis = self.fit(adata, adata_list, batch_key=batch_key, **self.params)
        self.adata_ = adata
        self.couplings_ = pis
        return pis

    def solve_dense_coupling(
        self,
        input_adata,
        input_iter_comb,
        use_rep='latent',
        alpha=0.1,
        tau_a=1,
        tau_b=1,
        epsilon=0.001,
    ):
        """Solve the same dense OT problems without constructing unused spot-pair graphs."""
        slice_list = input_adata.obs['slice_name']
        slice_name_df = pd.DataFrame(np.array(slice_list.unique()))
        pis = []
        for comb in input_iter_comb:
            i = slice_name_df.loc[comb[0]].values[0]
            j = slice_name_df.loc[comb[1]].values[0]
            print('Processing datasets {}'.format((i, j)))
            handle_adata = input_adata[(input_adata.obs['slice_name'] == i) | (input_adata.obs['slice_name'] == j)]
            ap = AlignmentProblem(adata=handle_adata)
            ap = ap.prepare(batch_key='slice_name', joint_attr=use_rep)
            ap = ap.solve(alpha=alpha, tau_a=tau_a, tau_b=tau_b, epsilon=epsilon)
            pis.append(ap.solutions[list(ap.solutions)[0]].transport_matrix)
        return pis

    def simple_contrastive_loss(
        self,
        z_he,
        z_omic,
        coords_he,
        coords_omic,
        spatial_sigma,
        temperature=0.1,
    ):
        z_he = F.normalize(z_he, dim=1)
        z_omic = F.normalize(z_omic, dim=1)
        logits = z_he @ z_omic.T / temperature

        with torch.no_grad():
            sim_he = z_he @ z_he.T
            sim_omic = z_omic @ z_omic.T
            q_sem = F.softmax((sim_he + sim_omic) / (2.0 * temperature), dim=1)
            dist2 = torch.cdist(coords_he, coords_omic).square()
            m_spa = torch.exp(-dist2 / (2.0 * spatial_sigma.square().clamp_min(1e-12)))
            q_local = q_sem * m_spa
            q_local = q_local / q_local.sum(dim=1, keepdim=True).clamp_min(1e-12)
            q_local_reverse = q_local.T
            q_local_reverse = q_local_reverse / q_local_reverse.sum(dim=1, keepdim=True).clamp_min(1e-12)
        loss_forward = -(q_local * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        loss_reverse = -(q_local_reverse * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
        return 0.5 * (loss_forward + loss_reverse)

    def simple_mapping_loss(self, z_src, z_tgt, transport, temperature=0.1):
        """Match cross-modal similarities to a detached dense OT soft matching."""
        target = torch.as_tensor(np.asarray(transport), dtype=z_src.dtype, device=z_src.device)
        target_forward = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
        target_reverse = target.T
        target_reverse = target_reverse / target_reverse.sum(dim=1, keepdim=True).clamp_min(1e-12)
        logits = F.normalize(z_src, dim=1) @ F.normalize(z_tgt, dim=1).T
        logits = logits / temperature
        loss_forward = -(target_forward.detach() * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        loss_reverse = -(target_reverse.detach() * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
        return 0.5 * (loss_forward + loss_reverse)

    def fit(
        self,
        adata,
        adata_list,
        batch_key='slice_name',
        hidden_dims=[512, 32],
        pre_epoch=300,
        total_epoch=500,
        iter_comb=None,
        beta=0.1,
        alpha1=1,
        alpha2=1,
        epsilon=0.001,
        contrastive_weight=1.0,
        mapping_weight=0.5,
        ot_update_interval=100,
        spatial_sigma_scale=2.0,
        context_weights=(1.0, 0.3, 0.1),
        contrastive_temperature=0.1,
    ):

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        np.random.seed(42)

        section_ids_he_omic1 = pd.Categorical([f'{adata.obs[batch_key].unique()[0]}_he', f'{adata.obs[batch_key].unique()[0]}_omic'])
        section_ids_he_omic2 = pd.Categorical([f'{adata.obs[batch_key].unique()[1]}_he', f'{adata.obs[batch_key].unique()[1]}_omic'])

        adata_he1 = ad.AnnData(
            X=adata_list[0].obsm['he'],
            obs=adata_list[0].obs.copy(),
            obsm=adata_list[0].obsm.copy(),
        )
        adata_he1.obs_names = [x + '_he' for x in adata_he1.obs_names]
        adata_he1.var_names = [x + '_he' for x in adata_he1.var_names]

        adata_he2 = ad.AnnData(
            X=adata_list[1].obsm['he'],
            obs=adata_list[1].obs.copy(),
            obsm=adata_list[1].obsm.copy(),
        )
        adata_he2.obs_names = [x + '_he' for x in adata_he2.obs_names]
        adata_he2.var_names = [x + '_he' for x in adata_he2.var_names]

        adata_omic1 = ad.AnnData(
            X=adata_list[0].X,
            obs=adata_list[0].obs.copy(),
            obsm=adata_list[0].obsm.copy(),
        )
        adata_omic1.obs_names = [x + '_omic' for x in adata_list[0].obs_names]
        adata_omic1.var_names = [x + '_omic' for x in adata_list[0].var_names]

        adata_omic2 = ad.AnnData(
            X=adata_list[1].X,
            obs=adata_list[1].obs.copy(),
            obsm=adata_list[1].obsm.copy(),
        )
        adata_omic2.obs_names = [x + '_omic' for x in adata_list[1].obs_names]
        adata_omic2.var_names = [x + '_omic' for x in adata_list[1].var_names]

        adata1 = ad.concat(
            [adata_he1, adata_omic1],
            join='outer',
            label='slice_name',
            keys=section_ids_he_omic1,
        )
        adata2 = ad.concat(
            [adata_he2, adata_omic2],
            join='outer',
            label='slice_name',
            keys=section_ids_he_omic2,
        )

        # prepare data
        edge1 = utils.edge_index_tensor_checked(adata_list[0], device)
        edge2 = utils.edge_index_tensor_checked(adata_list[1], device)
        x_he1 = utils.float_tensor(adata_list[0].obsm['he'], device)
        x_he2 = utils.float_tensor(adata_list[1].obsm['he'], device)
        x_omic1 = utils.float_tensor(adata_list[0].X, device)
        x_omic2 = utils.float_tensor(adata_list[1].X, device)
        coords1 = utils.float_tensor(adata_list[0].obsm['spatial'], device)
        coords2 = utils.float_tensor(adata_list[1].obsm['spatial'], device)

        # initialization of GAT
        model_he = GATAutoEncoder(hidden_dims=[x_he1.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        model_omic1 = GATAutoEncoder(hidden_dims=[x_omic1.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        model_omic2 = GATAutoEncoder(hidden_dims=[x_omic2.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        model = nn.ModuleList([model_he, model_omic1, model_omic2])
        sigma1 = utils.edge_length_scale(coords1, edge1, multiplier=spatial_sigma_scale)
        sigma2 = utils.edge_length_scale(coords2, edge2, multiplier=spatial_sigma_scale)

        def encode_all_modalities():
            (z_he1_base, out_he1) = model_he(x_he1, edge1)
            (z_he2_base, out_he2) = model_he(x_he2, edge2)
            (z_omic1_base, out_omic1) = model_omic1(x_omic1, edge1)
            (z_omic2_base, out_omic2) = model_omic2(x_omic2, edge2)

            z_he1 = utils.multiscale_latent_all_scales(z_he1_base, edge1, weights=context_weights)
            z_he2 = utils.multiscale_latent_all_scales(z_he2_base, edge2, weights=context_weights)
            z_omic1 = utils.multiscale_latent_all_scales(z_omic1_base, edge1, weights=context_weights)
            z_omic2 = utils.multiscale_latent_all_scales(z_omic2_base, edge2, weights=context_weights)

            return (z_he1_base, z_he2_base, z_omic1_base, z_omic2_base,
                    z_he1, z_he2, z_omic1, z_omic2, out_he1, out_he2,
                    out_omic1, out_omic2)

        def reconstruction_loss(outputs):
            (out_he1, out_he2, out_omic1, out_omic2) = outputs
            return F.mse_loss(out_he1, x_he1) + \
                   F.mse_loss(out_he2, x_he2) + \
                   F.mse_loss(out_omic1, x_omic1) + \
                   F.mse_loss(out_omic2, x_omic2)

        def write_latents(encoded):
            (z_he1_base, z_he2_base, z_omic1_base, z_omic2_base) = encoded[:4]
            (z_he1, z_he2, z_omic1, z_omic2) = encoded[4:8]

            adata.obsm['raw_latent'] = torch.cat([z_he1_base, z_he2_base], dim=0).detach().cpu().numpy()
            adata.obsm['latent'] = torch.cat([z_he1, z_he2], dim=0).detach().cpu().numpy()

            adata1.obsm['raw_latent'] = torch.cat([z_he1_base, z_omic1_base], dim=0).detach().cpu().numpy()
            adata1.obsm['latent'] = torch.cat([z_he1, z_omic1], dim=0).detach().cpu().numpy()

            adata2.obsm['raw_latent'] = torch.cat([z_he2_base, z_omic2_base], dim=0).detach().cpu().numpy()
            adata2.obsm['latent'] = torch.cat([z_he2, z_omic2], dim=0).detach().cpu().numpy()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        model.train()

        # warm-up. only calculating recon loss and contrastive loss
        pretrain_iter = tqdm(range(0, pre_epoch), desc='warm-up')
        for _ in pretrain_iter:
            optimizer.zero_grad()
            encoded = encode_all_modalities()
            (z_he1, z_he2, z_omic1, z_omic2) = encoded[4:8]
            recon_loss = reconstruction_loss(encoded[8:12])
            all_contrastive_loss = self.simple_contrastive_loss(z_he1,z_omic1,coords1,coords1,sigma1,contrastive_temperature) + \
                                   self.simple_contrastive_loss(z_he2, z_omic2, coords2, coords2, sigma2, contrastive_temperature)
            loss = recon_loss + contrastive_weight * all_contrastive_loss
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 5.0)
            optimizer.step()
            pretrain_iter.set_description(f'warm-up recon={recon_loss.item():.3f} contrastive={all_contrastive_loss.item():.3f}')

        with torch.no_grad():
            model.eval()
            encoded = encode_all_modalities()
            write_latents(encoded)
        pis = []
        epoch_iter = tqdm(range(pre_epoch, total_epoch), position=0)
        for epoch in epoch_iter:
            if (epoch - pre_epoch) % ot_update_interval == 0:
                print('Update OT soft targets at epoch {}'.format(epoch))
                write_latents(encoded)

                # HE1->HE2
                pi = self.solve_dense_coupling(
                    input_adata=adata,
                    input_iter_comb=iter_comb,
                    use_rep='latent',
                    alpha=beta,
                    tau_a=alpha1,
                    tau_b=alpha2,
                    epsilon=epsilon,
                )

                # HE1->ST1
                pi_he_omic1 = self.solve_dense_coupling(
                    input_adata=adata1,
                    input_iter_comb=iter_comb,
                    use_rep='latent',
                    alpha=beta,
                    tau_a=alpha1,
                    tau_b=alpha2,
                    epsilon=epsilon,
                )

                # HE2->ST2
                pi_he_omic2 = self.solve_dense_coupling(
                    input_adata=adata2,
                    input_iter_comb=iter_comb,
                    use_rep='latent',
                    alpha=beta,
                    tau_a=alpha1,
                    tau_b=alpha2,
                    epsilon=epsilon,
                )

            model.train()
            optimizer.zero_grad()
            encoded = encode_all_modalities()
            (z_he1, z_he2, z_omic1, z_omic2) = encoded[4:8]
            recon_loss = reconstruction_loss(encoded[8:12])
            contrastive_loss = self.simple_contrastive_loss(z_he1, z_omic1, coords1, coords1, sigma1, contrastive_temperature) +\
                               self.simple_contrastive_loss(z_he2, z_omic2, coords2, coords2, sigma2, contrastive_temperature)

            total_mapping_loss = self.simple_mapping_loss(z_he1, z_he2, pi[0], contrastive_temperature) + \
                                 self.simple_mapping_loss(z_he1, z_omic1, pi_he_omic1[0], contrastive_temperature) + \
                                 self.simple_mapping_loss(z_he2, z_omic2, pi_he_omic2[0], contrastive_temperature)

            loss = recon_loss + contrastive_weight * contrastive_loss + mapping_weight * total_mapping_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_iter.set_description(f'# Epoch {epoch}, loss={loss.item():.3f}, recon={recon_loss.item():.3f}, '
                                       f'contrastive={contrastive_loss.item():.3f}, mapping={total_mapping_loss.item():.3f}')
        pis.append(pi)
        pis.append(pi_he_omic1)
        pis.append(pi_he_omic2)
        pis = [np.asarray(x) for x in pis]
        with torch.no_grad():
            model.eval()
            encoded = encode_all_modalities()
            write_latents(encoded)
        return pis

    def train_refiner(
        self,
        expression,
        edge_index,
        device,
        hidden_dims=(512, 32),
        epochs=500,
    ):

        x = torch.as_tensor(expression, dtype=torch.float32, device=device)
        edge_index = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        model = GATAutoEncoder([x.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        model.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            (_, reconstructed) = model(x, edge_index)
            loss = F.mse_loss(reconstructed, x)
            loss.backward()
            optimizer.step()
        model.eval()
        return model

    def graph_diffusion(self, expression, adjacency, eta=0.1, steps=1):
        graph = adjacency.tocsr().astype(np.float32).copy()
        graph.setdiag(0)
        graph.eliminate_zeros()
        degree = np.asarray(graph.sum(axis=1)).ravel()
        P = sparse.diags(1.0 / degree) @ graph
        initial = np.asarray(expression, dtype=np.float32)
        diffused = initial.copy()
        for _ in range(steps):
            diffused = (1.0 - eta) * initial + eta * P.dot(diffused)
        return diffused

    def predict(
        self,
        adata_list,
        couplings,
        device=None,
        topk=6,
        diffusion_eta=1,
        diffusion_steps=3,
        use_gat_refiner=True,
        gat_weight=0.95,
        refiner_hidden_dims=(512, 32),
        refiner_epochs=500,
    ):
        """
        Parameters
        ----------
        adata_list : sequence of anndata.AnnData
            Sections carrying measured panels in layers["X_arr"], with spatial
            graphs in uns["adj"] and uns["edge_index"].
        couplings : list of numpy.ndarray
            Dense pis returned by train
        device : str or torch.device or None, default=None
            Use CUDA when available, otherwise CPU, if omitted.
        topk : int, default=6
            Retained entries per transport row before row normalization.
        diffusion_eta : float, default=1
            Neighbor weight in the original graph diffusion recurrence.
        diffusion_steps : int, default=3
            Number of diffusion steps.
        use_gat_refiner : bool, default=True
            Apply the original pair of GAT reconstruction models.
        gat_weight : float or pair of float, default=0.95
            GAT contribution to each final predicted panel. A scalar applies
            to both panels; a pair specifies (panelA2, panelB1) weights.
        refiner_hidden_dims : tuple of int, default=(512, 32)
            Hidden and latent dimensions of both reconstruction models.
        refiner_epochs : int, default=500
            Training epochs for each reconstruction model.

        Returns
        -------
        panelA2, panelB1 : numpy.ndarray
            Panel A predicted on section 2, and panel B predicted on section 1.
            raw_prediction_ and prediction_ store tuples in this same order.
        """
        device = device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.couplings_ = couplings
        self.refiners_ = None
        panelA1 = torch.tensor(adata_list[0].layers['X_arr'], dtype=torch.float32, device=device)
        t0 = torch.from_numpy(couplings[0]).squeeze(0).to(dtype=torch.float32, device=device)
        t1 = torch.from_numpy(couplings[1]).squeeze(0).to(dtype=torch.float32, device=device)
        (values, indices) = torch.topk(t1, k=min(topk, t1.shape[1]), dim=1)
        t1_topk = torch.zeros_like(t1)
        t1_topk.scatter_(1, indices, values)
        t1_topk = t1_topk / t1_topk.sum(dim=1, keepdim=True).clamp_min(1e-12)
        t0_reverse = t0.T
        (values, indices) = torch.topk(t0_reverse, k=min(topk, t0_reverse.shape[1]), dim=1)
        t0_reverse_topk = torch.zeros_like(t0_reverse)
        t0_reverse_topk.scatter_(1, indices, values)
        t0_reverse_topk = t0_reverse_topk / t0_reverse_topk.sum(dim=1, keepdim=True).clamp_min(1e-12)
        panelA2_raw = (t0_reverse_topk @ t1_topk @ panelA1).cpu().numpy()
        panelA2 = self.graph_diffusion(
            panelA2_raw,
            adata_list[1].uns['adj'],
            eta=diffusion_eta,
            steps=diffusion_steps,
        )
        panelB2 = torch.tensor(adata_list[1].layers['X_arr'], dtype=torch.float32, device=device)
        t2 = torch.from_numpy(couplings[2]).squeeze(0).to(dtype=torch.float32, device=device)
        (values, indices) = torch.topk(t2, k=min(topk, t2.shape[1]), dim=1)
        t2_topk = torch.zeros_like(t2)
        t2_topk.scatter_(1, indices, values)
        t2_topk = t2_topk / t2_topk.sum(dim=1, keepdim=True).clamp_min(1e-12)
        (values, indices) = torch.topk(t0, k=min(topk, t0.shape[1]), dim=1)
        t0_forward_topk = torch.zeros_like(t0)
        t0_forward_topk.scatter_(1, indices, values)
        t0_forward_topk = t0_forward_topk / t0_forward_topk.sum(dim=1, keepdim=True).clamp_min(1e-12)
        panelB1_raw = (t0_forward_topk @ t2_topk @ panelB2).cpu().numpy()
        panelB1 = self.graph_diffusion(
            panelB1_raw,
            adata_list[0].uns['adj'],
            eta=diffusion_eta,
            steps=diffusion_steps,
        )
        self.raw_prediction_ = (panelA2_raw, panelB1_raw)
        if use_gat_refiner:
            if np.isscalar(gat_weight):
                weight_a = weight_b = gat_weight
            else:
                weight_a, weight_b = gat_weight
            omics1_gat = self.train_refiner(
                expression=adata_list[0].layers['X_arr'],
                edge_index=adata_list[0].uns['edge_index'],
                device=device,
                hidden_dims=refiner_hidden_dims,
                epochs=refiner_epochs,
            )
            omics2_gat = self.train_refiner(
                expression=adata_list[1].layers['X_arr'],
                edge_index=adata_list[1].uns['edge_index'],
                device=device,
                hidden_dims=refiner_hidden_dims,
                epochs=refiner_epochs,
            )
            edge1 = torch.as_tensor(adata_list[0].uns['edge_index'], dtype=torch.long, device=device)
            edge2 = torch.as_tensor(adata_list[1].uns['edge_index'], dtype=torch.long, device=device)
            panelA2_ot = torch.as_tensor(panelA2_raw, dtype=torch.float32, device=device)
            panelB1_ot = torch.as_tensor(panelB1_raw, dtype=torch.float32, device=device)
            with torch.no_grad():
                (_, panelA2_refined) = omics1_gat(panelA2_ot, edge2)
                (_, panelB1_refined) = omics2_gat(panelB1_ot, edge1)
            panelA2 = (1 - weight_a) * panelA2 + weight_a * panelA2_refined.cpu().numpy()
            panelB1 = (1 - weight_b) * panelB1 + weight_b * panelB1_refined.cpu().numpy()
            self.refiners_ = (omics1_gat, omics2_gat)
        self.prediction_ = (panelA2, panelB1)
        return self.prediction_


class SpaNHDAPanel:
    """Low rank OT alignment and gene-panel prediction.
    """

    def __init__(
        self,
        hidden_dims=(512, 32),
        pre_epoch=300,
        total_epoch=500,
        beta=0.1,
        alpha1=1.0,
        alpha2=1.0,
        epsilon=0.001,
        rank=150,
        cost_matrix_rank=150,
        contrastive_weight=1.0,
        mapping_weight=0.5,
        ot_update_interval=100,
        spatial_sigma_scale=2.0,
        context_weights=(1.0, 0.3, 0.1),
        contrastive_temperature=0.1,
        contrastive_batch_size=1024,
        contrastive_exact_threshold=10000,
        contrastive_candidate_k=128,
        contrastive_anchor_batch_size=2048,
        ot_anchor_batch_size=1024,
        offload_during_ot=True,
    ):
        self.params = dict(
            hidden_dims=hidden_dims,
            pre_epoch=pre_epoch,
            total_epoch=total_epoch,
            beta=beta,
            alpha1=alpha1,
            alpha2=alpha2,
            epsilon=epsilon,
            rank=rank,
            cost_matrix_rank=cost_matrix_rank,
            contrastive_weight=contrastive_weight,
            mapping_weight=mapping_weight,
            ot_update_interval=ot_update_interval,
            spatial_sigma_scale=spatial_sigma_scale,
            context_weights=context_weights,
            contrastive_temperature=contrastive_temperature,
            contrastive_batch_size=contrastive_batch_size,
            contrastive_exact_threshold=contrastive_exact_threshold,
            contrastive_candidate_k=contrastive_candidate_k,
            contrastive_anchor_batch_size=contrastive_anchor_batch_size,
            ot_anchor_batch_size=ot_anchor_batch_size,
            offload_during_ot=offload_during_ot,
        )
        self.adata_ = None
        self.couplings_ = None
        self.raw_prediction_ = None
        self.prediction_ = None
        self.refiners_ = None

    def train(self, adata, adata_list, section_ids=None, batch_key='slice_name'):
        """Train alignment and return serializable low-rank OT factors.

        Parameters
        ----------
        adata : anndata.AnnData
            Combined observations in section-1-then-section-2 order.
        adata_list : sequence of anndata.AnnData
            Two measured gene panels with X, obsm["he"], obsm["spatial"],
            and uns["edge_index"].
        section_ids : sequence of str or None, default=None
            Section labels, inferred from batch_key if omitted.
        batch_key : str, default="slice_name"
            Observation column identifying the sections.

        Returns
        -------
        couplings : list of dict
            Cross-section H&E, section-1 H&E-to-omics, and section-2
            H&E-to-omics factors. Also stored in couplings_.
        """
        trained, couplings = self.fit(
            adata=adata,
            adata_list=adata_list,
            section_ids=section_ids,
            batch_key=batch_key,
            **self.params,
        )
        self.adata_ = trained
        self.couplings_ = couplings
        return couplings

    def sparse_contrastive_loss(
        self,
        z_he,
        z_omics,
        neighbor_indices,
        spatial_log_kernel,
        anchor_batch_size=1024,
        temperature=0.1,
    ):
        cell_count = z_he.shape[0]
        sample_size = min(max(int(anchor_batch_size), 1), cell_count)
        anchor_cpu = torch.arange(
            cell_count,
            dtype=torch.long,
        ) if sample_size == cell_count else torch.randperm(cell_count, device='cpu')[:sample_size]
        device = z_he.device
        anchors = anchor_cpu.to(device=device, non_blocking=True)
        candidates = neighbor_indices[anchor_cpu].to(device=device, non_blocking=True)
        log_kernel = spatial_log_kernel[anchor_cpu].to(device=device, dtype=z_he.dtype, non_blocking=True)
        z_he, z_omics = (F.normalize(z_he, dim=1), F.normalize(z_omics, dim=1))
        he_anchors, omics_anchors = (z_he[anchors], z_omics[anchors])
        he_candidates, omics_candidates = (z_he[candidates], z_omics[candidates])
        with torch.no_grad():
            semantic_score = (torch.einsum('bd,bkd->bk', he_anchors, he_candidates) + torch.einsum('bd,bkd->bk', omics_anchors, omics_candidates)) / (2.0 * temperature)
            target = F.softmax(semantic_score + log_kernel, dim=1)
        forward_logits = torch.einsum('bd,bkd->bk', he_anchors, omics_candidates) / temperature
        reverse_logits = torch.einsum('bd,bkd->bk', omics_anchors, he_candidates) / temperature
        forward_loss = -(target * F.log_softmax(forward_logits, dim=1)).sum(dim=1).mean()
        reverse_loss = -(target * F.log_softmax(reverse_logits, dim=1)).sum(dim=1).mean()
        return 0.5 * (forward_loss + reverse_loss)

    def exact_contrastive_loss(self, z_he, z_omics, coords, spatial_sigma, batch_size=128, temperature=0.1):
        cell_count = z_he.shape[0]
        batch_size = min(max(int(batch_size), 1), cell_count)
        z_he, z_omics = (F.normalize(z_he, dim=1), F.normalize(z_omics, dim=1))
        sigma_square = spatial_sigma.square().clamp_min(1e-12)
        with torch.no_grad():
            normalizer = torch.empty(cell_count, dtype=z_he.dtype, device=z_he.device)
            for start in range(0, cell_count, batch_size):
                stop = min(start + batch_size, cell_count)
                semantic = (z_he[start:stop] @ z_he.T + z_omics[start:stop] @ z_omics.T) / (2.0 * temperature)
                spatial = -torch.cdist(coords[start:stop], coords).square() / (2.0 * sigma_square)
                normalizer[start:stop] = torch.logsumexp(semantic + spatial, dim=1)
        forward_sum = z_he.new_zeros(())
        for start in range(0, cell_count, batch_size):
            stop = min(start + batch_size, cell_count)
            with torch.no_grad():
                semantic = (z_he[start:stop] @ z_he.T + z_omics[start:stop] @ z_omics.T) / (2.0 * temperature)
                spatial = -torch.cdist(coords[start:stop], coords).square() / (2.0 * sigma_square)
                target = torch.exp(semantic + spatial - normalizer[start:stop, None])
            logits = z_he[start:stop] @ z_omics.T / temperature
            forward_sum = forward_sum - (target * F.log_softmax(logits, dim=1)).sum()
        reverse_sum = z_he.new_zeros(())
        for start in range(0, cell_count, batch_size):
            stop = min(start + batch_size, cell_count)
            with torch.no_grad():
                semantic = (z_he @ z_he[start:stop].T + z_omics @ z_omics[start:stop].T) / (2.0 * temperature)
                spatial = -torch.cdist(coords, coords[start:stop]).square() / (2.0 * sigma_square)
                target = torch.exp(semantic + spatial - normalizer[:, None]).T
                target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            logits = z_omics[start:stop] @ z_he.T / temperature
            reverse_sum = reverse_sum - (target * F.log_softmax(logits, dim=1)).sum()
        return 0.5 * (forward_sum + reverse_sum) / cell_count

    def low_rank_mapping_loss(self, z_source, z_target, coupling, anchor_batch_size=64, temperature=0.1):
        q_cpu = torch.as_tensor(coupling['q'])
        r_cpu = torch.as_tensor(coupling['r'])
        g_cpu = torch.as_tensor(coupling['g'])

        source_count, target_count = (z_source.shape[0], z_target.shape[0])
        source_size = min(max(int(anchor_batch_size), 1), source_count)
        target_size = min(max(int(anchor_batch_size), 1), target_count)
        source_cpu = torch.arange(
            source_count,
            dtype=torch.long,
        ) if source_size == source_count else torch.randperm(source_count, device='cpu')[:source_size]
        target_cpu = torch.arange(
            target_count,
            dtype=torch.long,
        ) if target_size == target_count else torch.randperm(target_count, device='cpu')[:target_size]
        device, dtype = (z_source.device, z_source.dtype)
        source_indices = source_cpu.to(device=device, non_blocking=True)
        target_indices = target_cpu.to(device=device, non_blocking=True)
        with torch.no_grad():
            q = q_cpu.to(device=device, dtype=dtype, non_blocking=True)
            r = r_cpu.to(device=device, dtype=dtype, non_blocking=True)
            g = g_cpu.to(device=device, dtype=dtype, non_blocking=True).clamp_min(1e-12)
            forward_target = (q[source_indices] / g[None, :] @ r.T).clamp_min(0.0)
            forward_target = forward_target / forward_target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            reverse_target = (r[target_indices] / g[None, :] @ q.T).clamp_min(0.0)
            reverse_target = reverse_target / reverse_target.sum(dim=1, keepdim=True).clamp_min(1e-12)
            del q, r, g
        z_source, z_target = (F.normalize(z_source, dim=1), F.normalize(z_target, dim=1))
        forward_logits = z_source[source_indices] @ z_target.T / temperature
        reverse_logits = z_target[target_indices] @ z_source.T / temperature
        forward_loss = -(forward_target * F.log_softmax(forward_logits, dim=1)).sum(dim=1).mean()
        reverse_loss = -(reverse_target * F.log_softmax(reverse_logits, dim=1)).sum(dim=1).mean()
        return 0.5 * (forward_loss + reverse_loss)

    def solve_low_rank_coupling(self, data, batch_key, beta, alpha1, alpha2, epsilon, rank, cost_matrix_rank):
        problem = AlignmentProblem(adata=data)
        problem = problem.prepare(batch_key=batch_key, joint_attr='latent')
        problem = problem.solve(
            alpha=beta,
            tau_a=alpha1,
            tau_b=alpha2,
            epsilon=epsilon,
            rank=rank,
            cost_matrix_rank=cost_matrix_rank,
        )
        key = list(problem.solutions)[0]
        answer = problem.solutions[key]._output
        q = np.asarray(answer.q, dtype=np.float32)
        r = np.asarray(answer.r, dtype=np.float32)
        g = np.asarray(answer.g, dtype=np.float32)
        coupling = {'format': 'low_rank', 'q': q, 'r': r, 'g': g, 'shape': (
            q.shape[0],
            r.shape[0],
        ), 'source_names': np.asarray(problem.problems[key].adata_src.obs_names), 'target_names': np.asarray(problem.problems[key].adata_tgt.obs_names)}
        del answer, problem
        gc.collect()
        return coupling

    def fit(
        self,
        adata,
        adata_list,
        section_ids=None,
        batch_key='slice_name',
        hidden_dims=(512, 32),
        pre_epoch=300,
        total_epoch=500,
        beta=0.1,
        alpha1=1.0,
        alpha2=1.0,
        epsilon=0.001,
        rank=150,
        cost_matrix_rank=150,
        contrastive_weight=1.0,
        mapping_weight=0.5,
        ot_update_interval=50,
        spatial_sigma_scale=2.0,
        context_weights=(1.0, 0.3, 0.1),
        contrastive_temperature=0.1,
        contrastive_batch_size=1024,
        contrastive_exact_threshold=10000,
        contrastive_candidate_k=128,
        contrastive_anchor_batch_size=2048,
        ot_anchor_batch_size=1024,
        offload_during_ot=True,
    ):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        np.random.seed(42)
        torch.manual_seed(40)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(40)

        # data prepare
        labels = list(adata.obs[batch_key].unique()) if section_ids is None else list(section_ids)
        edge1 = utils.edge_index_tensor_checked(adata_list[0], device)
        edge2 = utils.edge_index_tensor_checked(adata_list[1], device)
        he1 = utils.float_tensor(adata_list[0].obsm['he'], device)
        he2 = utils.float_tensor(adata_list[1].obsm['he'], device)
        omics1 = utils.float_tensor(adata_list[0].X, device)
        omics2 = utils.float_tensor(adata_list[1].X, device)
        coords1 = utils.float_tensor(adata_list[0].obsm['spatial'], device)
        coords2 = utils.float_tensor(adata_list[1].obsm['spatial'], device)

        # initializing the GAT
        he_model = GATAutoEncoder(hidden_dims=[he1.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        omics1_model = GATAutoEncoder(hidden_dims=[omics1.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        omics2_model = GATAutoEncoder(hidden_dims=[omics2.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        model = nn.ModuleList([he_model, omics1_model, omics2_model])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)

        sigma1 = utils.edge_length_scale(coords1, edge1, spatial_sigma_scale)
        sigma2 = utils.edge_length_scale(coords2, edge2, spatial_sigma_scale)

        candidates1 = utils.spatial_knn_candidates_checked(
            adata_list[0].obsm['spatial'],
            sigma1,
            contrastive_candidate_k,
        ) if he1.shape[0] > contrastive_exact_threshold else None
        candidates2 = utils.spatial_knn_candidates_checked(
            adata_list[1].obsm['spatial'],
            sigma2,
            contrastive_candidate_k,
        ) if he2.shape[0] > contrastive_exact_threshold else None
        print(f"Contrastive modes: {labels[0]}={('exact' if candidates1 is None else 'KNN-sparse')}; {labels[1]}={('exact' if candidates2 is None else 'KNN-sparse')}")

        # Constructing data for OT
        he_omics1 = utils.transport_data(adata_list[0], f'{labels[0]}_he', f'{labels[0]}_omic', batch_key)
        he_omics2 = utils.transport_data(adata_list[1], f'{labels[1]}_he', f'{labels[1]}_omic', batch_key)

        def encode_modalities():
            raw_he1, output_he1 = he_model(he1, edge1)
            raw_he2, output_he2 = he_model(he2, edge2)
            raw_omics1, output_omics1 = omics1_model(omics1, edge1)
            raw_omics2, output_omics2 = omics2_model(omics2, edge2)
            return (raw_he1, raw_he2, raw_omics1, raw_omics2,
                    utils.multiscale_latent_checked(raw_he1, edge1, context_weights),
                    utils.multiscale_latent_checked(raw_he2, edge2, context_weights),
                    utils.multiscale_latent_checked(raw_omics1, edge1, context_weights),
                    utils.multiscale_latent_checked(raw_omics2, edge2, context_weights),
                    output_he1, output_he2, output_omics1, output_omics2)

        def contrastive_loss(latent_he, latent_omics, coords, sigma, candidates):
            if candidates is None:
                return self.exact_contrastive_loss(latent_he, latent_omics, coords, sigma,
                                                   batch_size=contrastive_batch_size,
                                                   temperature=contrastive_temperature)
            return self.sparse_contrastive_loss(latent_he, latent_omics, candidates[0], candidates[1],
                                                anchor_batch_size=contrastive_anchor_batch_size,
                                                temperature=contrastive_temperature)

        def reconstruction_loss(outputs):
            return F.mse_loss(outputs[0], he1) + F.mse_loss(outputs[1], he2) + \
                   F.mse_loss(outputs[2], omics1) + F.mse_loss(outputs[3], omics2)

        def write_transport_latents(encoded):
            latent_he1 = encoded[4].detach().cpu().numpy()
            latent_he2 = encoded[5].detach().cpu().numpy()
            latent_omics1 = encoded[6].detach().cpu().numpy()
            latent_omics2 = encoded[7].detach().cpu().numpy()
            adata.obsm['latent'] = np.concatenate([latent_he1, latent_he2])
            he_omics1.obsm['latent'] = np.concatenate([latent_he1, latent_omics1])
            he_omics2.obsm['latent'] = np.concatenate([latent_he2, latent_omics2])

        model.train()
        # warm-up phase: only use contrastive and recon loss
        warmup = tqdm(range(pre_epoch), desc='warm-up')
        for epoch in warmup:
            optimizer.zero_grad(set_to_none=True)
            encoded = encode_modalities()

            # recon loss
            reconstruction = reconstruction_loss(encoded[8:12])

            # contrastive loss
            contrastive_value1 = contrastive_loss(encoded[4], encoded[6], coords1, sigma1, candidates1)
            contrastive_value2 = contrastive_loss(encoded[5], encoded[7], coords2, sigma2, candidates2)
            loss = reconstruction + contrastive_weight * (contrastive_value1 + contrastive_value2)
            reconstruction_value = reconstruction.item()
            total_contrastive_value = contrastive_value1.item() + contrastive_value2.item()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 5.0)
            optimizer.step()
            del loss, reconstruction, contrastive_value1, contrastive_value2, encoded

            for module in model.modules():
                if hasattr(module, 'attentions'):
                    module.attentions = None
                if hasattr(module, '_alpha'):
                    module._alpha = None

            if epoch % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()

            warmup.set_description(f'warm-up recon={reconstruction_value:.3f} contrastive={total_contrastive_value:.3f}')

        # incorporate map loss during the alternating phase
        couplings = None
        training = tqdm(range(pre_epoch, total_epoch))
        for epoch in training:
            if (epoch - pre_epoch) % ot_update_interval == 0:
                print(f'Update low-rank OT soft matching at epoch {epoch}')
                optimizer.zero_grad(set_to_none=True)
                couplings = None
                model.eval()
                with torch.no_grad():
                    encoded = encode_modalities()
                    write_transport_latents(encoded)
                del encoded

                if offload_during_ot and device == 'cuda':
                    he1, he2 = (he1.cpu(), he2.cpu())
                    omics1, omics2 = (omics1.cpu(), omics2.cpu())
                    coords1, coords2 = (coords1.cpu(), coords2.cpu())
                    edge1, edge2 = (edge1.cpu(), edge2.cpu())
                    sigma1, sigma2 = (sigma1.cpu(), sigma2.cpu())

                if device == 'cuda':
                    torch.cuda.empty_cache()
                gc.collect()

                # HE1->HE1
                coupling_he = self.solve_low_rank_coupling(adata, batch_key, beta, alpha1, alpha2,
                                                           epsilon, rank, cost_matrix_rank)

                # HE1->omic1
                coupling_omics1 = self.solve_low_rank_coupling(he_omics1, batch_key, beta, alpha1, alpha2,
                                                               epsilon, rank, cost_matrix_rank)

                # HE2->omic2
                coupling_omics2 = self.solve_low_rank_coupling(he_omics2, batch_key, beta, alpha1, alpha2,
                                                               epsilon, rank, cost_matrix_rank)

                couplings = [coupling_he, coupling_omics1, coupling_omics2]
                del coupling_he, coupling_omics1, coupling_omics2

                if hasattr(jax, 'clear_caches'):
                    jax.clear_caches()
                gc.collect()

                if offload_during_ot and device == 'cuda':
                    he1, he2 = (he1.to(device), he2.to(device))
                    omics1, omics2 = (omics1.to(device), omics2.to(device))
                    coords1, coords2 = (coords1.to(device), coords2.to(device))
                    edge1, edge2 = (edge1.to(device), edge2.to(device))
                    sigma1, sigma2 = (sigma1.to(device), sigma2.to(device))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            encoded = encode_modalities()

            # recon loss
            reconstruction = reconstruction_loss(encoded[8:12])
            reconstruction_value = reconstruction.item()
            reconstruction.backward(retain_graph=True)
            del reconstruction

            # contrastive1 and contrastive2 loss
            contrastive1 = contrastive_loss(encoded[4], encoded[6], coords1, sigma1, candidates1)
            contrastive1_value = contrastive1.item()
            (contrastive_weight * contrastive1).backward(retain_graph=True)
            del contrastive1

            contrastive2 = contrastive_loss(encoded[5], encoded[7], coords2, sigma2, candidates2)
            contrastive2_value = contrastive2.item()
            (contrastive_weight * contrastive2).backward(retain_graph=True)
            del contrastive2

            ot_pairs = (
                (encoded[4], encoded[5], couplings[0]),
                (encoded[4], encoded[6], couplings[1]),
                (encoded[5], encoded[7], couplings[2]),
            )

            # mapping loss
            mapping_value = 0.0
            for pair_index, (source, target, coupling) in enumerate(ot_pairs):
                ot_component = self.low_rank_mapping_loss(source, target, coupling, anchor_batch_size=ot_anchor_batch_size, temperature=contrastive_temperature)
                mapping_value += ot_component.item()
                (mapping_weight * ot_component).backward(retain_graph=pair_index < 2)
                del ot_component

            del source, target, coupling, ot_pairs, encoded

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # total = recon + contrastive + mapping
            total_value = reconstruction_value + contrastive_weight * (contrastive1_value + contrastive2_value) + mapping_weight * mapping_value
            training.set_description(f'Epoch {epoch}, loss={total_value:.3f}, recon={reconstruction_value:.3f}, '
                                     f'contrasitve={contrastive1_value + contrastive2_value:.3f}, ot-latent={mapping_value:.3f}')

        model.eval()
        with torch.no_grad():
            encoded = encode_modalities()
            adata.obsm['raw_latent'] = np.concatenate([encoded[0].cpu().numpy(), encoded[1].cpu().numpy()])
            adata.obsm['latent'] = np.concatenate([encoded[4].cpu().numpy(), encoded[5].cpu().numpy()])
        del encoded
        if device == 'cuda':
            torch.cuda.empty_cache()
        return (adata, couplings)

    def map_expression(self, expression, transport, device, reverse=False):
        """Apply and row-normalize a factorized OT plan without constructing the full matrix."""
        q = torch.as_tensor(np.asarray(transport['q']), dtype=torch.float32, device=device)
        r = torch.as_tensor(np.asarray(transport['r']), dtype=torch.float32, device=device)
        g = torch.as_tensor(
            np.asarray(transport['g']),
            dtype=torch.float32,
            device=device,
        ).reshape(-1).clamp_min(1e-12)
        expression = torch.as_tensor(expression, dtype=torch.float32, device=device)
        if reverse:
            left, right = (r, q)
        else:
            left, right = (q, r)
        mapped = left @ (right.T @ expression / g[:, None])
        row_mass = left @ (right.sum(dim=0) / g)
        mapped = mapped / row_mass[:, None].clamp_min(1e-12)
        return mapped

    def train_refiner(self, expression, edge_index, device, hidden_dims=(128, 32), epochs=200):

        x = torch.as_tensor(expression, dtype=torch.float32, device=device)
        edge_index = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        model = GATAutoEncoder([x.shape[1], hidden_dims[0], hidden_dims[1]]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        model.train()
        epoch_iter = tqdm(range(epochs), desc='Train GAT refiner')
        for _ in epoch_iter:
            optimizer.zero_grad()
            _, reconstructed = model(x, edge_index)
            loss = F.mse_loss(reconstructed, x)
            loss.backward()
            optimizer.step()
            epoch_iter.set_postfix(loss=f'{loss.item():.4f}')
        model.eval()
        return model

    def graph_diffusion(self, expression, adjacency, eta=1, steps=1):
        graph = adjacency.tocsr().astype(np.float32).copy()
        graph.setdiag(0)
        graph.eliminate_zeros()
        degree = np.asarray(graph.sum(axis=1)).ravel()
        transition = sparse.diags(1.0 / degree) @ graph
        initial = np.asarray(expression, dtype=np.float32)
        diffused = initial.copy()
        for _ in range(steps):
            diffused = (1.0 - eta) * initial + eta * transition.dot(diffused)
        return diffused

    def predict(
        self,
        adata_list,
        couplings,
        device=None,
        diffusion_eta=1,
        diffusion_steps=3,
        use_gat_refiner=False,
        gat_weight=0.1,
        refiner_hidden_dims=(128, 32),
        refiner_epochs=200,
    ):
        """Predict both missing panels from supplied low-rank OT factors.

        Parameters
        ----------
        adata_list : sequence of anndata.AnnData
            Two sections carrying measured panels in X and target graphs in
            uns["adj"]. Optional GAT refinement also uses uns["edge_index"].
        couplings : list of dict
            Three factor dictionaries returned by train or loaded from an HBC
            checkpoint. Prediction never starts alignment training.
        device : str or torch.device or None, default=None
            Mapping/refinement device; use CUDA when available, else CPU, if omitted.
        diffusion_eta : float, default=1
            Neighbor contribution to graph diffusion.
        diffusion_steps : int, default=3
            Number of diffusion steps, matching HBC_big_SpaNHDA.
        use_gat_refiner : bool, default=False
            Enable the optional GAT block, which is commented out in the reference.
        gat_weight : float, default=0.1
            GAT contribution to the final expression blend.
        refiner_hidden_dims : tuple of int, default=(128, 32)
            Hidden and latent dimensions of the optional graph autoencoders.
        refiner_epochs : int, default=200
            Training epochs for each optional refiner.

        Returns
        -------
        panelA2, panelB1 : numpy.ndarray
            Panel A on section 2 and panel B on section 1. raw_prediction_ and
            prediction_ store tuples in the same order.
        """
        device = device if device is not None else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.couplings_ = couplings
        self.refiners_ = None
        panelA1 = torch.tensor(adata_list[0].X, dtype=torch.float32, device=device)
        he1_panelA = self.map_expression(
            expression=panelA1,
            transport=couplings[1],
            device=device,
            reverse=False,
        )
        panelA2_raw = self.map_expression(
            expression=he1_panelA,
            transport=couplings[0],
            device=device,
            reverse=True,
        ).cpu().numpy()
        panelA2 = self.graph_diffusion(
            panelA2_raw,
            adata_list[1].uns['adj'],
            steps=diffusion_steps,
            eta=diffusion_eta,
        )
        panelB2 = torch.tensor(adata_list[1].X, dtype=torch.float32, device=device)
        he2_panelB = self.map_expression(
            expression=panelB2,
            transport=couplings[2],
            device=device,
            reverse=False,
        )
        panelB1_raw = self.map_expression(
            expression=he2_panelB,
            transport=couplings[0],
            device=device,
            reverse=False,
        ).cpu().numpy()
        panelB1 = self.graph_diffusion(
            panelB1_raw,
            adata_list[0].uns['adj'],
            steps=diffusion_steps,
            eta=diffusion_eta,
        )
        self.raw_prediction_ = (panelA2_raw, panelB1_raw)
        if use_gat_refiner:
            omics1_gat = self.train_refiner(
                adata_list[0].X,
                adata_list[0].uns['edge_index'],
                device,
                hidden_dims=refiner_hidden_dims,
                epochs=refiner_epochs,
            )
            omics2_gat = self.train_refiner(
                adata_list[1].X,
                adata_list[1].uns['edge_index'],
                device,
                hidden_dims=refiner_hidden_dims,
                epochs=refiner_epochs,
            )
            edge1 = torch.as_tensor(adata_list[0].uns['edge_index'], dtype=torch.long, device=device)
            edge2 = torch.as_tensor(adata_list[1].uns['edge_index'], dtype=torch.long, device=device)
            panelA2_ot = torch.as_tensor(panelA2_raw, dtype=torch.float32, device=device)
            panelB1_ot = torch.as_tensor(panelB1_raw, dtype=torch.float32, device=device)
            with torch.no_grad():
                _, panelA2_refined = omics1_gat(panelA2_ot, edge2)
                _, panelB1_refined = omics2_gat(panelB1_ot, edge1)
            panelA2 = (1 - gat_weight) * panelA2 + gat_weight * panelA2_refined.cpu().numpy()
            panelB1 = (1 - gat_weight) * panelB1 + gat_weight * panelB1_refined.cpu().numpy()
            self.refiners_ = (omics1_gat, omics2_gat)
        self.prediction_ = (panelA2, panelB1)
        return self.prediction_


class SpaNHDAMo:
    class _DirectAutoEncoder(GATAutoEncoder):

        def forward(self, features, edge_index):
            h1 = F.elu(self.conv1(features, edge_index))
            h2 = self.conv2(h1, edge_index, attention=False)
            self.conv3.lin_l.data = self.conv2.lin_l.transpose(0, 1)
            self.conv3.lin_r.data = self.conv2.lin_r.transpose(0, 1)
            self.conv4.lin_l.data = self.conv1.lin_l.transpose(0, 1)
            self.conv4.lin_r.data = self.conv1.lin_r.transpose(0, 1)
            h3 = F.elu(self.conv3(
                h2, edge_index, tie_attention=self.conv1.attentions
            ))
            h4 = self.conv4(h3, edge_index, attention=False)
            return h2, h4

    def __init__(
        self,
        hidden_dims=(256, 32),
        pre_epoch=300,
        total_epoch=800,
        beta=0.2,
        alpha1=0.9,
        alpha2=0.9,
        epsilon=1e-3,
        rank=2048,
        cost_matrix_rank=2048,
        mapping_weight=0.3,
        ot_update_interval=50,
        context_weights=(1.0, 0.1, 0.02),
        contrastive_temperature=0.07,
        ot_anchor_batch_size=2000,
        graph_k=4,
    ):
        self.params = dict(
            hidden_dims=hidden_dims,
            pre_epoch=pre_epoch,
            total_epoch=total_epoch,
            beta=beta,
            alpha1=alpha1,
            alpha2=alpha2,
            epsilon=epsilon,
            rank=rank,
            cost_matrix_rank=cost_matrix_rank,
            mapping_weight=mapping_weight,
            ot_update_interval=ot_update_interval,
            context_weights=context_weights,
            contrastive_temperature=contrastive_temperature,
            ot_anchor_batch_size=ot_anchor_batch_size,
            graph_k=graph_k,
        )
        self.coupling_ = None
        self.couplings_ = None

    def train(
        self,
        source_adata,
        target_adata,
        device=None,
        source_name="source",
        target_name="target",
    ):
        return self.fit(
            source_adata=source_adata,
            target_adata=target_adata,
            device=device,
            source_name=source_name,
            target_name=target_name,
            **self.params,
        )

    def solve_low_rank_coupling(
        self, data, batch_key, beta, alpha1, alpha2, epsilon, rank,
        cost_matrix_rank,
    ):
        return SpaNHDAPanel.solve_low_rank_coupling(
            self, data, batch_key, beta, alpha1, alpha2, epsilon, rank,
            None,
        )

    def low_rank_mapping_loss(
        self, z_source, z_target, coupling, anchor_batch_size=64,
        temperature=0.1,
    ):

        q = torch.as_tensor(coupling["q"])
        r = torch.as_tensor(coupling["r"])
        if q.shape[0] != z_source.shape[0] or r.shape[0] != z_target.shape[0]:
            raise ValueError(
                "Low-rank coupling dimensions do not match the latent representations."
            )
        return SpaNHDAPanel.low_rank_mapping_loss(
            self, z_source, z_target, coupling,
            anchor_batch_size=anchor_batch_size,
            temperature=temperature,
        )

    def fit(
        self,
        source_adata,
        target_adata,
        device=None,
        source_name="source",
        target_name="target",
        hidden_dims=(256, 32),
        total_epoch=800,
        pre_epoch=300,
        ot_update_interval=50,
        mapping_weight=0.3,
        contrastive_temperature=0.07,
        ot_anchor_batch_size=2000,
        context_weights=(1.0, 0.1, 0.02),
        beta=0.2,
        alpha1=0.9,
        alpha2=0.9,
        epsilon=1e-3,
        rank=2048,
        cost_matrix_rank=2048,
        graph_k=4,
    ):
        from utils import graph_construction

        device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

        def names(adata):
            return np.asarray(
                adata.obs["raw_obs_names"].astype(str)
                if "raw_obs_names" in adata.obs
                else adata.obs_names.astype(str)
            )

        source, target = source_adata.copy(), target_adata.copy()
        source_barcodes, target_barcodes = names(source), names(target)
        if (
            len(np.unique(source_barcodes)) != len(source_barcodes)
            or len(np.unique(target_barcodes)) != len(target_barcodes)
        ):
            raise ValueError("Source and target cell names must be unique.")
        source.obs["raw_obs_names"] = source_barcodes
        target.obs["raw_obs_names"] = target_barcodes
        source.obs_names = [f"{name}__source" for name in source_barcodes]
        target.obs_names = [f"{name}__target" for name in target_barcodes]
        graph_construction.cal_spatial_network(source, model="KNN", k_cutoff=graph_k)
        graph_construction.cal_spatial_network(target, model="KNN", k_cutoff=graph_k)
        x_source = utils.float_tensor(source.X, device)
        x_target = utils.float_tensor(target.X, device)
        edge_source = utils.edge_index_tensor_checked(source, device)
        edge_target = utils.edge_index_tensor_checked(target, device)
        source_model = self._DirectAutoEncoder(
            [x_source.shape[1], hidden_dims[0], hidden_dims[1]]
        ).to(device)
        target_model = self._DirectAutoEncoder(
            [x_target.shape[1], hidden_dims[0], hidden_dims[1]]
        ).to(device)
        optimizer = torch.optim.Adam(
            list(source_model.parameters()) + list(target_model.parameters()),
            lr=1e-3,
            weight_decay=1e-4,
        )
        source_transport = ad.AnnData(
            X=np.zeros((source.n_obs, 1), dtype=np.float32),
            obs=source.obs.copy(),
            obsm={"spatial": np.asarray(source.obsm["spatial"], dtype=np.float32)},
        )
        target_transport = ad.AnnData(
            X=np.zeros((target.n_obs, 1), dtype=np.float32),
            obs=target.obs.copy(),
            obsm={"spatial": np.asarray(target.obsm["spatial"], dtype=np.float32)},
        )
        transport_data = ad.concat(
            [source_transport, target_transport],
            label="modality",
            keys=[source_name, target_name],
        )

        def encode():
            raw_source, reconstructed_source = source_model(x_source, edge_source)
            raw_target, reconstructed_target = target_model(x_target, edge_target)
            latent_source = utils.multiscale_latent_checked(
                raw_source, edge_source, context_weights
            )
            latent_target = utils.multiscale_latent_checked(
                raw_target, edge_target, context_weights
            )
            return (
                latent_source, latent_target,
                reconstructed_source, reconstructed_target,
            )

        def update_ot():
            source_model.eval()
            target_model.eval()
            with torch.no_grad():
                latent_source, latent_target, _, _ = encode()
                transport_data.obsm["latent"] = np.concatenate([
                    latent_source.cpu().numpy(), latent_target.cpu().numpy()
                ])
            coupling = self.solve_low_rank_coupling(
                transport_data, "modality", beta, alpha1, alpha2, epsilon,
                min(rank, source.n_obs, target.n_obs),
                min(cost_matrix_rank, source.n_obs, target.n_obs),
            )
            coupling_source = np.asarray(coupling["source_names"]).astype(str)
            if set(coupling_source) == set(target.obs_names):
                coupling["q"], coupling["r"] = coupling["r"], coupling["q"]
                coupling["source_names"], coupling["target_names"] = (
                    coupling["target_names"], coupling["source_names"]
                )
            source_order = {
                name: index for index, name in enumerate(
                    np.asarray(coupling["source_names"]).astype(str)
                )
            }
            target_order = {
                name: index for index, name in enumerate(
                    np.asarray(coupling["target_names"]).astype(str)
                )
            }
            coupling["q"] = np.asarray(coupling["q"])[
                [source_order[name] for name in source.obs_names]
            ]
            coupling["r"] = np.asarray(coupling["r"])[
                [target_order[name] for name in target.obs_names]
            ]
            coupling["source_names"] = np.asarray(source.obs_names)
            coupling["target_names"] = np.asarray(target.obs_names)
            coupling["shape"] = (source.n_obs, target.n_obs)
            return coupling

        pre_epoch = min(max(int(pre_epoch), 0), int(total_epoch))
        warmup = tqdm(range(pre_epoch), desc=f"{source_name}-{target_name} warm-up")
        for _ in warmup:
            optimizer.zero_grad(set_to_none=True)
            _, _, reconstructed_source, reconstructed_target = encode()
            reconstruction = (
                F.mse_loss(reconstructed_source, x_source)
                + F.mse_loss(reconstructed_target, x_target)
            )
            reconstruction.backward()
            torch.nn.utils.clip_grad_norm_(
                list(source_model.parameters()) + list(target_model.parameters()), 5.0
            )
            optimizer.step()
            warmup.set_postfix(recon=f"{reconstruction.item():.4f}")

        coupling = None
        training = tqdm(
            range(pre_epoch, int(total_epoch)),
            desc=f"Direct {source_name}-{target_name} OT alignment",
        )
        for epoch in training:
            if coupling is None or (epoch - pre_epoch) % int(ot_update_interval) == 0:
                coupling = update_ot()
            source_model.train()
            target_model.train()
            optimizer.zero_grad(set_to_none=True)
            latent_source, latent_target, reconstructed_source, reconstructed_target = encode()
            reconstruction = (
                F.mse_loss(reconstructed_source, x_source)
                + F.mse_loss(reconstructed_target, x_target)
            )
            ot_loss = self.low_rank_mapping_loss(
                latent_source, latent_target, coupling,
                anchor_batch_size=ot_anchor_batch_size,
                temperature=contrastive_temperature,
            )
            (reconstruction + mapping_weight * ot_loss).backward()
            torch.nn.utils.clip_grad_norm_(
                list(source_model.parameters()) + list(target_model.parameters()), 5.0
            )
            optimizer.step()
            training.set_postfix(
                recon=f"{reconstruction.item():.4f}", ot=f"{ot_loss.item():.4f}"
            )

        coupling = update_ot()
        coupling["relation"] = f"{source_name}_to_{target_name}"
        coupling["source_barcodes"] = source_barcodes
        coupling["target_barcodes"] = target_barcodes
        coupling["uses_barcode_pairing"] = False
        del x_source, x_target, source_model, target_model, transport_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.coupling_ = coupling
        self.couplings_ = [coupling]
        return coupling