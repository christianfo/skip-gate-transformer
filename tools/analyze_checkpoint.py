
import sys
import os
import torch
import torch.nn.functional as F

def analyze_checkpoint(path):
    if not os.path.exists(path):
        print(f"Error: Path {path} does not exist.")
        return

    print(f"Analyzing Checkpoint: {path}")
    ckpt = torch.load(path, map_location='cpu')
    state_dict = ckpt['model']
    
    layers = {}
    for name, param in state_dict.items():
        if name.startswith('layer_gate_weights.'):
            idx = int(name.split('.')[-1])
            if idx not in layers: layers[idx] = {'skips': None, 'res': 1.0}
            layers[idx]['skips'] = F.softplus(param).mean().item()
        elif name.startswith('residual_scale.'):
            idx = int(name.split('.')[-1])
            if idx not in layers: layers[idx] = {'skips': 0.0, 'res': 1.0}
            layers[idx]['res'] = F.softplus(param).item()
            
    print("\n=== ROUTING ANALYSIS FROM WEIGHTS (Final Step) ===")
    valid_layers = {k: v for k, v in layers.items() if v['skips'] is not None}
    
    if not valid_layers:
        print("No gate weights found. Is this a gated model?")
        return

    sorted_layers = sorted(valid_layers.items(), key=lambda x: x[1]['skips'])
    
    print("\nMOST ACTIVE LAYERS (Lowest Skip Magnitude):")
    for idx, data in sorted_layers[:10]:
        print(f"Layer {idx:2d}: ResScale={data['res']:.4f}, SkipMagnitude={data['skips']:.4f}")
        
    print("\nMOST SILENT LAYERS (Highest Skip Magnitude):")
    for idx, data in sorted_layers[-10:]:
        print(f"Layer {idx:2d}: ResScale={data['res']:.4f}, SkipMagnitude={data['skips']:.4f}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tools/analyze_checkpoint.py <path_to_checkpoint.pt>")
    else:
        analyze_checkpoint(sys.argv[1])
