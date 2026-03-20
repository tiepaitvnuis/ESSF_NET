from .mamba_vision import MambaVision_sim
import torch
from torch import nn

# by mingya zhang  dg20330034@smail.nju.edu.cn 2024 08 16

class HMTUNet(nn.Module):
    
    def __init__(self, 
                    input_channels=3,
                    num_classes=3,
                    depths=[1, 3, 8, 4],
                    num_heads=[2, 4, 8, 16],
                    window_size=[8, 8, 14, 7],
                    dim=80,
                    in_dim=32,
                    mlp_ratio=4,
                    resolution=224,
                    drop_path_rate=0.2,
                    load_ckpt_path=None,
                    **kwargs):
        
        super().__init__()
        
        self.load_ckpt_path = load_ckpt_path
        self.num_classes = num_classes
        
        self.hmtunet = MambaVision_sim(
                depths=depths,
                num_heads=num_heads,
                window_size=window_size,
                dim=dim,
                in_dim=in_dim,
                mlp_ratio=mlp_ratio,
                resolution=resolution,
                drop_path_rate=drop_path_rate,
                num_classes=num_classes,
                use_moe_encoder=kwargs.get('use_moe_encoder', False), 
                use_moe_decoder=kwargs.get('use_moe_decoder', False), 
                moe_experts=kwargs.get('moe_experts', 4),        
                moe_topk=kwargs.get('moe_topk', 2)            
        )
        
        # Tự động load weight nếu có đường dẫn
        if self.load_ckpt_path is not None:
            self.load_from()
        
    
    def forward(self, x):
        return self.hmtunet(x)
    
    
    def load_from(self):
        if self.load_ckpt_path is not None:
            print(f"Loading weights from: {self.load_ckpt_path}")
            try:
                # Fix lỗi weights_only cho các bản torch mới
                checkpoint = torch.load(self.load_ckpt_path, map_location='cpu', weights_only=False)
            except TypeError:
                checkpoint = torch.load(self.load_ckpt_path, map_location='cpu')
            
            # Lấy state_dict từ checkpoint
            pretrained_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
            model_dict = self.hmtunet.state_dict()
            
            # --- PHẦN 1: LOAD ENCODER & XỬ LÝ MOE TRANSFER ---
            new_encoder_dict = {}
            
            for k, v in pretrained_dict.items():
                # 1.1: Nếu key khớp hoàn toàn (Conv, Norm, Mixer...) -> Load bình thường
                if k in model_dict:
                    new_encoder_dict[k] = v
                
                # 1.2: KỸ THUẬT MOE-FICATION (Quan trọng nhất để tăng Dice)
                # Nếu pre-trained là MLP (ví dụ: levels.2.blocks.0.mlp.fc1.weight)
                # Nhưng model hiện tại dùng MoE (ví dụ: levels.2.blocks.0.moe.experts.0.net.0.weight)
                elif "mlp" in k:
                    # Tạo prefix tương ứng cho MoE bằng cách thay 'mlp' thành 'moe'
                    # Ví dụ: levels.2.blocks.0.mlp... -> levels.2.blocks.0.moe...
                    moe_base_key = k.replace("mlp", "moe") 
                    
                    # Xác định xem weight này thuộc lớp nào của MLP (fc1 hay fc2)
                    # Mapping: 
                    # mlp.fc1 -> expert.net[0] (Linear đầu)
                    # mlp.fc2 -> expert.net[3] (Linear cuối, sau GELU/Dropout)
                    expert_suffix = ""
                    if "fc1" in k:
                        expert_suffix = "net.0" 
                    elif "fc2" in k:
                        expert_suffix = "net.3"
                    
                    # Lấy phần đuôi (weight hay bias)
                    param_type = k.split('.')[-1] # 'weight' hoặc 'bias'
                    
                    if expert_suffix:
                        # Copy weight của MLP này vào TẤT CẢ các experts (ví dụ 4 experts)
                        # Giả định tối đa 8 experts để vòng lặp quét, nếu ko có key thì bỏ qua
                        for i in range(8): 
                            # Tạo key đích: ...moe.experts.0.net.0.weight
                            target_key = moe_base_key.replace(f"mlp.{k.split('mlp.')[1]}", f"experts.{i}.{expert_suffix}.{param_type}")
                            
                            # Nếu key đích tồn tại trong model MoE
                            if target_key in model_dict:
                                # Copy weight từ MLP sang Expert
                                if model_dict[target_key].shape == v.shape:
                                    new_encoder_dict[target_key] = v.clone()
                                    
                                    # [MẸO] Thêm nhiễu nhẹ (Noise) để phá vỡ tính đối xứng
                                    # Giúp các expert bắt đầu giống nhau nhưng sẽ học khác đi nhanh hơn
                                    if "weight" in param_type:
                                        noise = torch.randn_like(v) * 0.01
                                        new_encoder_dict[target_key] += noise

            # Update Encoder
            model_dict.update(new_encoder_dict)
            print(f'Encoder update (with MoE expansion): {len(new_encoder_dict)} keys')

            # --- PHẦN 2: LOAD DECODER (Mapping từ Encoder sang Decoder) ---
            # Giữ nguyên logic cũ của bạn nhưng áp dụng cho cả key MoE vừa tạo
            decoder_map_dict = {}
            
            # Dùng new_encoder_dict để map, vì nó đã chứa cả weight thường và weight MoE đã convert
            for k, v in new_encoder_dict.items():
                new_k = None
                if 'levels.0' in k:
                    new_k = k.replace('levels.0', 'layers_up.3')
                elif 'levels.1' in k: 
                    new_k = k.replace('levels.1', 'layers_up.2')
                elif 'levels.2' in k: 
                    new_k = k.replace('levels.2', 'layers_up.1')
                elif 'levels.3' in k: 
                    new_k = k.replace('levels.3', 'layers_up.0')
                
                if new_k and new_k in model_dict:
                    decoder_map_dict[new_k] = v # Load weight encoder vào decoder tương ứng

            model_dict.update(decoder_map_dict)
            print(f'Decoder update: {len(decoder_map_dict)} keys')
            
            # Load tất cả vào model
            missing_keys, unexpected_keys = self.hmtunet.load_state_dict(model_dict, strict=False)
            print("Model weights loaded successfully!")