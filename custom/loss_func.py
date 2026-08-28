import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn.functional as F


def get_true_boundary_loss(seg_pred, knn_idx, gt, margin=0.35, diff_weight=1.5):
    """
    Boundary metric loss: based on KNN neighborhoods, pull same-class features together and push different-class features apart,
    optimizing hard palate boundary segmentation.
    Parameters:
        seg_pred: [B, N, C] model output logits, consistent with the base loss input
        knn_idx:  [B, N, k] KNN indices computed from point cloud coordinates, k = number of neighbors (recommended 8~16)
        gt:       [B, N] ground truth labels, 0 = hard palate, 1 = background, 255 = invalid points
        margin:   float, minimum margin between different classes, empirical value 0.35, adjustable per dataset
        diff_weight: float, weight for different-class loss, empirical value 1.5, strengthens boundary constraint
    Returns:
        total_loss: scalar, boundary metric loss value
    Core principles:
        1. Neighborhood feature extraction: obtain neighbor features for each point via KNN indices;
        2. Same/different class masks: distinguish whether each point's neighbors belong to the same tissue or different tissues based on ground truth;
        3. Same-class loss: minimize L1 distance among same-class point features, making hard palate interior / background interior more consistent and reducing fragmentation;
        4. Different-class loss: if the distance between different-class features is less than margin, a loss is generated, forcing hard palate and background features apart to optimize boundaries;
        5. Loss combination: weighted fusion of same-class and different-class losses, with emphasis on different-class constraint (boundary optimization).
    Applicable scenarios:
        Fine segmentation at the junctions of hard palate with gingiva/teeth in oral hard palate segmentation, improving boundary F1 and HD95 metrics.
    """
    B, N, k = knn_idx.shape
    C = seg_pred.shape[-1]  # number of classes

    # 1. extract neighbor features for each point (flatten KNN indices for easy gather)
    knn_flat = knn_idx.reshape(B, -1)  # [B, N*k]
    # extract logits of neighborhood points by KNN indices, reshape to [B, N, k, C]
    a=knn_flat.unsqueeze(-1).expand(-1, -1, C)
    seg_knn = seg_pred.gather(1,a ).view(B, N, k, C)
    # expand center point features to [B, N, 1, C] for convenient distance computation with neighborhood features
    seg_center = seg_pred.unsqueeze(2)

    # 2. generate same/different-class masks, filtering out invalid labels (255)
    gt_knn = gt.gather(1, knn_flat).view(B, N, k)  # [B, N, k],labels of neighbor points
    # same-class mask: center point and neighborhood point have the same label and it's not an invalid label, marked as 1
    same_mask = ((gt.unsqueeze(-1) == gt_knn) & (gt.unsqueeze(-1) != 255) & (gt_knn != 255)).float()
    # diff-class mask: center point and neighborhood point have different labels and neither is an invalid label, marked as 1
    diff_mask = 1.0 - same_mask

    # 3. soften probabilities: convert logits to a probability distribution for more stable distance computation and to avoid gradient fluctuation
    p_center = F.softmax(seg_center, dim=-1)  # [B, N, 1, C]
    p_knn = F.softmax(seg_knn, dim=-1)        # [B, N, k, C]

    # 4. same-class loss: minimize the L1 distance between features of same-class points to achieve "pulling together same-classes"
    # L1 distance is more robust to outliers than L2 and avoids gradient explosion
    same_dist = torch.sum(torch.abs(p_center - p_knn), dim=-1)  # [B, N, k]
    loss_same = (same_dist * same_mask).mean()  # only compute loss for valid same-class points

    # 5. diff-class loss: maximize the margin between features of diff-class points to achieve "pushing apart diff-classes"
    # if the diff-class feature distance is smaller than margin, a loss is produced to force a larger gap
    diff_dist = torch.sum(torch.abs(p_center - p_knn), dim=-1)  # [B, N, k]
    loss_diff = F.relu(margin - diff_dist) * diff_mask  # only compute loss for valid diff-class points
    loss_diff = loss_diff.mean()

    # 6. combined loss: weighted fusion, emphasizing the diff-class constraint (boundary optimization)
    total_loss = loss_same + diff_weight * loss_diff

    return total_loss



class AnatomicalPriorLoss(nn.Module):
    """
    Anatomical prior loss: combining oral hard palate anatomical characteristics, achieving dual constraints via feature distribution + spatial coordinate constraints.
    Core design:
        1. Feature distribution constraint: use KL divergence to constrain the consistency of feature distributions among same-class neighbor points, reinforcing tissue continuity;
        2. Spatial coordinate constraint: penalize hard palate predictions in the lower oral region, aligning with the anatomical prior that the hard palate is located in the upper oral cavity.
    Applicable scenarios:
        Resolve deviations in hard palate prediction caused by oral scan shifts or patient bite differences, enhancing the medical plausibility of segmentation results.
    """
    def __init__(self, temp=0.5, margin=0.3, kl_weight=1.0, diff_weight=0.5, coord_weight=0.1, y_thresh=0.0):
        super().__init__()
        # temp: Temperature coefficient for softening probability distribution; larger values yield smoother distributions and more stable training.
        self.temp = temp
        # Margin threshold for inter-class feature separation, consistent with boundary loss.
        self.margin = margin
        # Weight for KL divergence (intra-class distribution constraint).
        self.kl_weight = kl_weight
        # Weight for inter-class margin loss.
        self.diff_weight = diff_weight
        # Weight for spatial coordinate constraint.
        self.coord_weight = coord_weight
        # Y-axis threshold; points below this are considered lower oral region (alveolar, gingiva) and are prohibited from predicting hard palate.
        self.y_thresh = y_thresh

    def forward(self, seg_pred, knn_idx, gt, pts):
        """
        Forward pass: combine feature distribution constraint and spatial coordinate constraint to compute anatomical prior loss.
        Parameters:
            seg_pred: [B, N, C] model output logits
            knn_idx:  [B, N, k] KNN indices
            gt:       [B, N] ground truth labels
            pts:      [B, N, 3] point cloud coordinates (XYZ), used for spatial constraint
        Returns:
            total_loss: scalar, total anatomical prior loss
        """
        B, N, k = knn_idx.shape
        C = seg_pred.size(-1)
        knn_flat = knn_idx.reshape(B, -1)  # [B, N*k]

        # 1. Extract neighborhood features, consistent with boundary loss
        seg_knn = seg_pred.gather(1, knn_flat.unsqueeze(-1).expand(-1, -1, C)).view(B, N, k, C)
        seg_center = seg_pred.unsqueeze(2)  # [B, N, 1, C]

        # 2. Soften probabilities via temperature to smooth distribution and improve training stability
        # p_center uses log_softmax, p_knn uses softmax, which meets the input requirements of KL divergence
        p_center = F.log_softmax(seg_center / self.temp, dim=-1)
        p_knn = F.softmax(seg_knn / self.temp, dim=-1)

        # 3. Same-class constraint: KL divergence measures feature discrepancy among same-class points; smaller = more consistent
        # Build same-class mask, ignore invalid labels
        gt_knn = gt.gather(1, knn_flat).view(B, N, k)
        same_mask = ((gt.unsqueeze(-1) == gt_knn) & (gt.unsqueeze(-1) != 255) & (gt_knn != 255)).float()
        # KL-Divergence: KL(P||Q) measures distribution difference between P (center-point) and Q (neighbo-point)
        kl_loss = F.kl_div(p_center, p_knn, reduction='none').sum(-1)  # [B, N, k]
        loss_same = (kl_loss * same_mask).mean()  # only compute KL loss for valid same-class points

        # 4. Diff-class constraint: enforce margin to separate features across different tissue classes
        diff_mask = 1.0 - same_mask
        diff_dist = torch.sum(torch.abs(p_center - p_knn), dim=-1)  # [B, N, k]
        loss_diff = F.relu(self.margin - diff_dist) * diff_mask
        loss_diff = loss_diff.mean()

        # 5. Spatial coordinate constraint: penalize hard palate predictions in lower oral region (core anatomical prior)
        # Extract hard palate probability (class 0 = hard palate)
        palatal_prob = F.softmax(seg_pred, dim=-1)[..., 0]  # [B, N]
        # Build lower-region mask: Y < threshold and not invalid
        lower_region_mask = ((pts[..., 1] < self.y_thresh) & (gt != 255)).float()  # [B, N]
        # Penalty: higher probability in lower region→larger loss
        coord_loss = torch.mean(palatal_prob * lower_region_mask)

        # 6. Combine anatomical prior loss: fuse same/diff/coord constraints
        total_loss = self.kl_weight * loss_same + self.diff_weight * loss_diff + self.coord_weight * coord_loss

        return total_loss


def cal_loss(pred, gold, smoothing=False, ignore_index=255):
    '''
    Base cross-entropy loss, optional label smoothing, adapted for point cloud segmentation.
    Parameters:
        pred: [B, N, C] model output logits, B=batch, N=number of points, C=number of classes (hard palate + background)
        gold: [B, N] ground truth labels, 0 = hard palate, 1 = background (teeth, gingiva, etc.), 255 = invalid points
        smoothing: bool, whether to enable label smoothing, default False
        ignore_index: int, label value to ignore, default 255 (invalid points)
    Returns:
        loss: scalar, base segmentation loss value
    Core principles:
        1. Label smoothing: convert one-hot labels to slightly noisy labels (e.g., eps=0.2) to reduce overfitting risk;
        2. Cross-entropy loss: measures the discrepancy between model predicted probability distribution and ground truth labels, the foundation for classification tasks;
        3. Ignore invalid points: avoid interference from invalid scan points on loss computation, improving training stability.
    '''
    # Flatten ground truth labels to 1D to match cross-entropy input format
    gold = gold.contiguous().view(-1)
    # Reshape pred logits to [B*N, C] to satisfy F.cross_entropy input requirements
    pred = pred.reshape(-1, pred.size(-1))

    if smoothing:
        # Label smoothing: reduce the extremity of one-hot labels to improve generalization
        eps = 0.2  # smoothing coefficient, empirical value, adjustable per dataset
        n_class = pred.size(1)  # get number of classes

        # Generate smoothed labels: true class weight 1-eps, other classes share eps equally
        one_hot = torch.zeros_like(pred).scatter(1, gold.view(-1, 1), 1)
        one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
        # Apply log_softmax to pred logits to compute log probabilities
        log_prb = F.log_softmax(pred, dim=1)
        # Compute smoothed cross-entropy loss
        loss = -(one_hot * log_prb).sum(dim=1).mean()
    else:
        # Standard cross-entropy loss, ignoring invalid labels
        loss = F.cross_entropy(
            pred, gold, reduction='mean',
            ignore_index=ignore_index
        )

    return loss

class OralHardPalateTotalLoss(nn.Module):
    """
    Total composite loss for oral hard palate segmentation: integrates base segmentation loss, boundary metric loss, and anatomical prior loss.
    Core functions:
        1. Supports on/off control for each sub-loss, suitable for ablation studies;
        2. Weighted fusion of sub-losses for joint optimization;
        3. Returns each sub-loss value for convenient training monitoring and result analysis.
    Ablation study adaptation:
        By toggling use_boundary, use_anatomical parameters, the independent contributions of boundary loss and anatomical prior loss can be verified;
        By adjusting weight coefficients of each loss, model performance can be optimized.
    """
    def __init__(
        self,
        use_smoothing=True,  # whether to enable label smoothing
        use_boundary=True,   # whether to enable boundary metric loss
        use_anatomical=True, # whether to enable anatomical prior loss
        base_weight=1.0,     # weight for base loss
        boundary_weight=0.3, # weight for boundary loss
        anatomical_weight=0.2, # weight for anatomical prior loss
        ignore_index=255,    # invalid label
        # boundary loss parameters
        boundary_margin=0.35,
        boundary_diff_weight=1.5,
        # anatomical prior loss parameters
        anat_temp=0.5,
        anat_margin=0.3,
        anat_kl_weight=1.0,
        anat_diff_weight=0.5,
        anat_coord_weight=0.1,
        anat_y_thresh=0.0
    ):
        super().__init__()
        # Loss switches
        self.use_smoothing = use_smoothing
        self.use_boundary = use_boundary
        self.use_anatomical = use_anatomical
        # Loss weights
        self.base_weight = base_weight
        self.boundary_weight = boundary_weight
        self.anatomical_weight = anatomical_weight
        # Base loss parameters
        self.ignore_index = ignore_index

        # Initialize each sub-loss
        # Base segmentation loss (label smoothing cross-entropy)
        # Boundary metric loss (function form, no initialization needed)
        # Anatomical prior loss (class form, needs initialization)
        if self.use_anatomical:
            self.anat_loss = AnatomicalPriorLoss(
                temp=anat_temp,
                margin=anat_margin,
                kl_weight=anat_kl_weight,
                diff_weight=anat_diff_weight,
                coord_weight=anat_coord_weight,
                y_thresh=anat_y_thresh
            )

    def forward(self, seg_pred, gt, knn_idx=None, pts=None):
        """
        Forward pass: integrate each sub-loss to compute total composite loss.
        Parameters:
            seg_pred: [B, N, C] model output logits
            gt:       [B, N] ground truth labels
            knn_idx:  [B, N, k] KNN indices, required for boundary loss and anatomical prior loss
            pts:      [B, N, 3] point cloud coordinates, required for anatomical prior loss
        Returns:
            total_loss: scalar, total composite loss
            loss_dict: dictionary, contains each sub-loss value for monitoring and analysis
        """
        loss_dict = {}

        # 1. Base segmentation loss
        base_loss = cal_loss(seg_pred, gt, smoothing=self.use_smoothing, ignore_index=self.ignore_index)
        loss_dict['base_loss'] = base_loss.item()  # save sub-loss value for monitoring
        weighted_base_loss = self.base_weight * base_loss
        total_loss = weighted_base_loss

        # 2. Boundary metric loss (optional)
        if self.use_boundary:
            if knn_idx is None:
                raise ValueError("When boundary loss is enabled, KNN index knn_idx must be provided")
            boundary_loss = get_true_boundary_loss(seg_pred, knn_idx, gt, margin=0.35, diff_weight=1.5)
            loss_dict['boundary_loss'] = boundary_loss.item()
            weighted_boundary = self.boundary_weight * boundary_loss
            total_loss += weighted_boundary

        # 3. Anatomical prior loss (optional)
        if self.use_anatomical:
            if knn_idx is None or pts is None:
                raise ValueError("When anatomical prior loss is enabled, KNN index knn_idx and point cloud coordinates pts must be provided")
            anatomical_loss = self.anat_loss(seg_pred, knn_idx, gt, pts)
            loss_dict['anatomical_loss'] = anatomical_loss.item()
            weighted_anotomical = self.anatomical_weight * anatomical_loss
            total_loss += weighted_anotomical

        # Save total loss value
        loss_dict['total_loss'] = total_loss.item()

        return total_loss, loss_dict