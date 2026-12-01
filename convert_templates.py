#!/usr/bin/env python3
"""
Convert digit_templates.npz (from Python vision.py) to binary format for C++ DigitTemplates.
Run this from the bingo_helper directory where digit_templates.npz exists.
"""

import numpy as np
import struct
import sys
from pathlib import Path

def convert_templates(npz_path: str, output_path: str):
    """Convert .npz templates to binary format."""
    
    print(f"Loading {npz_path}...")
    data = np.load(npz_path, allow_pickle=False)
    
    templates = data["templates"]  # Shape: (N, 1024) float32
    labels = data["labels"]        # Shape: (N,) strings
    
    print(f"Loaded {templates.shape[0]} templates, each {templates.shape[1]} floats")
    print(f"Labels: {labels[:10]}... (showing first 10)")
    
    # Verify format
    if templates.ndim != 2 or templates.shape[1] != 1024:
        print(f"ERROR: Expected (N, 1024), got {templates.shape}")
        return False
    
    if templates.dtype != np.float32:
        print(f"Converting from {templates.dtype} to float32")
        templates = templates.astype(np.float32)
    
    # Verify labels
    labels = [str(l) for l in labels]
    if len(labels) != templates.shape[0]:
        print(f"ERROR: Label count {len(labels)} != template count {templates.shape[0]}")
        return False
    
    # Write binary format:
    # [num_templates: int32][labels: char x N][template_data: float32 x N x 1024]
    print(f"Writing {output_path}...")
    with open(output_path, "wb") as f:
        # Number of templates (int32)
        f.write(struct.pack("<i", templates.shape[0]))
        
        # Labels (1 byte each, '0'-'9')
        for label in labels:
            if len(label) != 1 or not label.isdigit():
                print(f"WARNING: Label '{label}' is not a single digit")
            f.write(label[0].encode('ascii'))
        
        # Template data (float32, 1024 per template)
        for i in range(templates.shape[0]):
            f.write(templates[i].tobytes())
    
    # Verify
    file_size = Path(output_path).stat().st_size
    expected = 4 + templates.shape[0] + templates.shape[0] * 1024 * 4
    print(f"Written {file_size} bytes (expected ~{expected})")
    
    if file_size == expected:
        print("SUCCESS: Binary templates created!")
        return True
    else:
        print("ERROR: Size mismatch")
        return False


def generate_synthetic(output_path: str):
    """Generate synthetic templates using OpenCV (fallback)."""
    import cv2
    
    print("Generating synthetic templates...")
    templates = []
    labels = []
    
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 1
    
    for d in range(10):
        label = str(d)
        tmpl = np.zeros((32, 32), dtype=np.uint8)
        
        text = label
        baseline = 0
        text_size = cv2.getTextSize(text, font_face, font_scale, thickness, baseline)
        
        org = ((32 - text_size[0][0]) // 2, (32 + text_size[0][1]) // 2)
        cv2.putText(tmpl, text, org, font_face, font_scale, 255, thickness)
        
        # Normalize (same as C++ DigitTemplates::normalize_vector)
        vec = tmpl.astype(np.float32).ravel()
        vec = (vec > 0).astype(np.float32)  # Binary
        mean = vec.mean()
        vec -= mean
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec /= norm
        
        templates.append(vec)
        labels.append(label)
    
    templates = np.array(templates, dtype=np.float32)
    labels = np.array(labels)
    
    # Save as .npz for reference
    np.savez("digit_templates_synthetic.npz", templates=templates, labels=labels)
    print("Saved synthetic .npz")
    
    # Convert to binary
    return convert_templates("digit_templates_synthetic.npz", output_path)


if __name__ == "__main__":
    # Default paths
    base_dir = Path(__file__).parent if "__file__" in globals() else Path.cwd()
    npz_path = base_dir / "digit_templates.npz"
    output_path = base_dir / "bingo_cpp" / "assets" / "digit_templates.bin"
    
    if len(sys.argv) > 1:
        npz_path = Path(sys.argv[1])
    if len(sys.argv) > 2:
        output_path = Path(sys.argv[2])
    
    print(f"Input:  {npz_path}")
    print(f"Output: {output_path}")
    
    if npz_path.exists():
        success = convert_templates(str(npz_path), str(output_path))
    else:
        print(f"File not found: {npz_path}")
        print("Generating synthetic templates instead...")
        success = generate_synthetic(str(output_path))
    
    sys.exit(0 if success else 1)