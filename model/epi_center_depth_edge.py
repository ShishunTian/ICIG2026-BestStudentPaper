import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)


class EPIEdgeExtractor(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=64):
        super().__init__()
        self.conv_in = ConvBlock(in_channels, hidden_dim)
        # 用于计算极线方向上的特征差异
        self.q_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.k_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.edge_out = nn.Sequential(
            nn.Conv2d(4, hidden_dim, 3, 1, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, l, r, t, b, c):

        if l.shape[1] == 6:
            l, _ = torch.split(l, 3, dim=1)
            r, _ = torch.split(r, 3, dim=1)
            t, _ = torch.split(t, 3, dim=1)
            b, _ = torch.split(b, 3, dim=1)

        f_l, f_r, f_t, f_b, f_c = map(self.conv_in, [l, r, t, b, c])
        
        Q = self.q_proj(f_c)
        edge_maps = []
        

        for f_ref in [f_l, f_r, f_t, f_b]:
            K = self.k_proj(f_ref)
            sim = torch.sum(Q * K, dim=1, keepdim=True) / (Q.size(1) ** 0.5)
            edge_maps.append(1.0 - torch.sigmoid(sim)) 
            

        return self.edge_out(torch.cat(edge_maps, dim=1))

class EPIDepthExtractor(nn.Module):
    def __init__(self, max_disp=2, hidden_dim=64):
        super().__init__()
        self.max_disp = max_disp
        self.conv_in = ConvBlock(3, hidden_dim)

        cost_channels = 8 * (2 * max_disp + 1)
        self.depth_out = nn.Sequential(
            nn.Conv2d(cost_channels, hidden_dim, 3, 1, 1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True)
        )

    def shift_tensor(self, tensor, dx, dy):
        if dx == 0 and dy == 0:
            return tensor
            
        B, C, H, W = tensor.shape

        pad_left = dx if dx > 0 else 0
        pad_right = -dx if dx < 0 else 0
        pad_top = dy if dy > 0 else 0
        pad_bottom = -dy if dy < 0 else 0

        padded = F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), mode='replicate')

        y_start = 0 if dy > 0 else -dy
        x_start = 0 if dx > 0 else -dx
        
        return padded[:, :, y_start : y_start + H, x_start : x_start + W]

    def forward(self, around_clip):
        B, V, C, H, W = around_clip.shape
        flat_img = around_clip.view(-1, C, H, W)
        feats = self.conv_in(flat_img).view(B, V, -1, H, W)
        
        f_center = feats[:, 4]
        offsets = [(-1,-1), (0,-1), (1,-1), (-1,0), (1,0), (-1,1), (0,1), (1,1)]
        
        cost_volume = []
        for i, (dx, dy) in enumerate(offsets):
            v_idx = i if i < 4 else i + 1
            f_ref = feats[:, v_idx]
            
            for d in range(-self.max_disp, self.max_disp + 1):
                shifted = self.shift_tensor(f_ref, d*dx, d*dy)
                cost = torch.mean(torch.abs(f_center - shifted), dim=1, keepdim=True)
                cost_volume.append(cost)
                
        return self.depth_out(torch.cat(cost_volume, dim=1))



class EdgeSemanticEnhancer_Concat(nn.Module):

    def __init__(self, sem_dim=256, edge_dim=64):
        super().__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(sem_dim + edge_dim, sem_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(sem_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(sem_dim, sem_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(sem_dim)
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, sam_feat, edge_feat):

        sam_up = F.interpolate(sam_feat, size=edge_feat.shape[2:], mode='bilinear', align_corners=False)
        concat_feat = torch.cat([sam_up, edge_feat], dim=1)
        enhanced = self.fuse_conv(concat_feat)
        return F.relu(sam_up + self.gamma * enhanced, inplace=True)



class DepthSemanticFusion(nn.Module):
    def __init__(self, sem_dim=256, depth_dim=64):
        super().__init__()
        # 生成深度亲和力矩阵的投影层
        self.d_proj1 = nn.Conv2d(depth_dim, 32, 1)
        self.d_proj2 = nn.Conv2d(depth_dim, 32, 1)
        
        self.sem_transform = nn.Sequential(
            nn.Conv2d(sem_dim, sem_dim, 3, 1, 1),
            nn.BatchNorm2d(sem_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, enhanced_sem, depth_feat):
        B, C_d, H, W = depth_feat.shape

        H_sub, W_sub = H // 2, W // 2
        d_sub = F.adaptive_avg_pool2d(depth_feat, (H_sub, W_sub))
        sem_sub = F.adaptive_avg_pool2d(enhanced_sem, (H_sub, W_sub))

        D_q = self.d_proj1(d_sub).view(B, 32, -1).permute(0, 2, 1) # [B, HW, 32]
        D_k = self.d_proj2(d_sub).view(B, 32, -1) # [B, 32, HW]

        affinity = F.softmax(torch.bmm(D_q, D_k), dim=-1)

        V_sem = sem_sub.view(B, enhanced_sem.size(1), -1).permute(0, 2, 1) # [B, HW, C_sem]
        smoothed_sem = torch.bmm(affinity, V_sem).permute(0, 2, 1).view(B, -1, H_sub, W_sub)

        smoothed_sem = F.interpolate(smoothed_sem, size=(H, W), mode='bilinear', align_corners=False)
        return self.sem_transform(enhanced_sem + smoothed_sem)


class ECNetInspiredArchitecture(nn.Module):
    def __init__(self, sem_dim=256, hidden_dim=64):
        super().__init__()

        self.edge_extractor = EPIEdgeExtractor(hidden_dim=hidden_dim)
        self.depth_extractor = EPIDepthExtractor(hidden_dim=hidden_dim)
        

        self.edge_semantic_enhancer = EdgeSemanticEnhancer_Concat(sem_dim=sem_dim, edge_dim=hidden_dim)
        self.depth_semantic_fusion = DepthSemanticFusion_Simple(sem_dim=sem_dim, depth_dim=hidden_dim)

        self.final_head = nn.Sequential(
            nn.Conv2d(sem_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=1)
        )

    def forward(self, images_left, images_right, images_top, images_bottom, 
                images_clip, around_images_clip, image_embeddings):
        """
        images_*: [B, 3 (or 6), 224, 224]
        around_images_clip: [B, 9, 3, 224, 224]
        image_embeddings: [B, 256, 64, 64]
        """

        f_edge = self.edge_extractor(images_left, images_right, images_top, images_bottom, images_clip)

        f_depth = self.depth_extractor(around_images_clip)

        enhanced_sem = self.edge_semantic_enhancer(image_embeddings, f_edge)

        final_sem = self.depth_semantic_fusion(enhanced_sem, f_depth)

        res_rgb = self.final_head(final_sem)
        output = images_clip + res_rgb 
        
        return output



class WarpFusionDepth():
    def __init__(self):

        self.epi_warp = None
        
    def warp(self, images_left, images_right, images_top, images_bottom, images_clip, around_images_clip,image_embeddings):
        self.epi_warp = ECNetInspiredArchitecture().cuda().to(torch.bfloat16)
        fused_feature = self.epi_warp(images_left, images_right, images_top, images_bottom, 
                images_clip, around_images_clip,image_embeddings)
        return fused_feature