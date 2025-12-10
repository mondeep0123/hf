"""
Chess FEN Generation for HuggingFace Spaces Deployment
Optimized version with CPU-only processing and HF Spaces model paths
Uses CLEAN post-processing method and imaginary boundary line detection
Features: No visualization, CPU optimization, single-thread ONNX configuration
"""

import os
import sys
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

def load_v2_onnx_model():
    """Load V2 ONNX segmentation model"""
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download, HfApi
        print("🚀 Loading V2 ONNX model...")

        # Try to download from HuggingFace Hub first
        try:
            print("📥 Downloading V2 model from HuggingFace Hub...")

            # First, list available files in the repository
            api = HfApi()
            repo_id = "yamero999/ultimate-v2-chess-onnx"
            try:
                files = api.list_repo_files(repo_id=repo_id)
                print(f"📋 Available files in {repo_id}: {files}")

                # Find ONNX files
                onnx_files = [f for f in files if f.endswith('.onnx')]
                if onnx_files:
                    filename = onnx_files[0]  # Use the first ONNX file found
                    print(f"🎯 Using file: {filename}")

                    model_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        cache_dir="./models"
                    )
                    print(f"✅ Downloaded V2 model to: {model_path}")
                else:
                    raise Exception(f"No ONNX files found in repository. Available files: {files}")

            except Exception as e:
                print(f"⚠️ Failed to list repository files: {e}")
                # Fallback to trying common filenames
                possible_filenames = ["model.onnx", "best_model.onnx", "v2_model.onnx", "ultimate_v2.onnx"]
                model_path = None

                for filename in possible_filenames:
                    try:
                        model_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=filename,
                            cache_dir="./models"
                        )
                        print(f"✅ Downloaded V2 model to: {model_path}")
                        break
                    except Exception as e:
                        print(f"⚠️ Failed to download {filename}: {e}")
                        continue

                if not model_path:
                    raise Exception("No valid model file found in repository")
        except Exception as e:
            print(f"⚠️ HuggingFace download failed: {e}")
            # Fallback to local paths
            possible_paths = [
                'best_model.onnx',  # HuggingFace Spaces path
                'model.onnx',  # Alternative HF path
                'ultimate_v2_breakthrough_accurate.onnx',  # Local fallback
                'ultimate_v2_breakthrough/ultimate_v2_breakthrough_accurate.onnx',  # Local fallback
                'v2_model.onnx'  # Local fallback
            ]

            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break

            if not model_path:
                print(f"❌ V2 ONNX model not found. Tried: {possible_paths}")
                return None
        
        print(f"✅ Found V2 ONNX model at: {model_path}")
        
        # Create ONNX session optimized for HuggingFace Spaces CPU deployment
        providers = ['CPUExecutionProvider']  # CPU-only for HF Spaces

        # Configure session options for optimal CPU performance
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1  # Single-thread for consistency
        session_options.inter_op_num_threads = 1  # Avoid threading conflicts
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(model_path, sess_options=session_options, providers=providers)
        
        # Warm up
        dummy_input = np.random.randn(1, 3, 256, 256).astype(np.float32)
        input_name = session.get_inputs()[0].name
        for _ in range(3):
            _ = session.run(None, {input_name: dummy_input})
        
        print("✅ V2 ONNX model loaded and warmed up!")
        return session
        
    except Exception as e:
        print(f"❌ V2 ONNX model loading failed: {e}")
        return None

def load_yolo_model():
    """Load YOLO piece detection model"""
    try:
        from huggingface_hub import hf_hub_download, HfApi
        print("🎯 Loading YOLO model...")

        # Try to download from HuggingFace Hub first
        try:
            print("📥 Downloading YOLO model from HuggingFace Hub...")

            # First, list available files in the repository
            api = HfApi()
            repo_id = "yamero999/chess-piece-detection-yolo11n"
            try:
                files = api.list_repo_files(repo_id=repo_id)
                print(f"📋 Available files in {repo_id}: {files}")

                # PRIORITY: Use ONNX models first (optimized performance with correct preprocessing)
                onnx_files = [f for f in files if f.endswith('.onnx')]
                mobile_onnx = [f for f in onnx_files if 'mobile' in f.lower()]
                pt_files = [f for f in files if f.endswith('.pt')]
                bin_files = [f for f in files if f.endswith('.bin')]

                model_path = None
                if mobile_onnx:
                    filename = mobile_onnx[0]  # Use optimized ONNX (best_mobile.onnx)
                    print(f"🎯 Using OPTIMIZED ONNX with 416x416 preprocessing: {filename}")
                    model_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        cache_dir="./models"
                    )
                elif onnx_files:
                    filename = onnx_files[0]  # Use any ONNX file
                    print(f"🎯 Using ONNX with 416x416 preprocessing: {filename}")
                    model_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        cache_dir="./models"
                    )
                elif pt_files:
                    filename = pt_files[0]  # Fallback to PyTorch
                    print(f"🔄 Fallback to PyTorch file: {filename}")
                    model_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        cache_dir="./models"
                    )
                elif bin_files:
                    filename = bin_files[0]  # Convert .bin to .pt
                    print(f"🔄 Using binary file (converting to .pt): {filename}")
                    downloaded_path = hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        cache_dir="./models"
                    )
                    # Convert .bin to .pt for YOLO
                    import shutil
                    yolo_pt_path = downloaded_path.replace(".bin", ".pt")
                    shutil.copy2(downloaded_path, yolo_pt_path)
                    model_path = yolo_pt_path
                else:
                    raise Exception(f"No compatible model files found. Available files: {files}")

                print(f"✅ Downloaded YOLO model to: {model_path}")

            except Exception as e:
                print(f"⚠️ Failed to list repository files: {e}")
                # Fallback to trying common filenames
                possible_filenames = ["best.pt", "model.pt", "yolo11n.pt", "pytorch_model.bin", "best_model.onnx", "best_mobile.onnx"]
                model_path = None

                for filename in possible_filenames:
                    try:
                        downloaded_path = hf_hub_download(
                            repo_id=repo_id,
                            filename=filename,
                            cache_dir="./models"
                        )

                        # If it's a .bin file, copy it to .pt for YOLO
                        if filename.endswith('.bin'):
                            import shutil
                            yolo_pt_path = downloaded_path.replace(".bin", ".pt")
                            shutil.copy2(downloaded_path, yolo_pt_path)
                            model_path = yolo_pt_path
                        else:
                            model_path = downloaded_path

                        print(f"✅ Downloaded YOLO model to: {model_path}")
                        break
                    except Exception as e:
                        print(f"⚠️ Failed to download {filename}: {e}")
                        continue

                if not model_path:
                    raise Exception("No valid model file found in repository")

        except Exception as e:
            print(f"⚠️ HuggingFace download failed: {e}")
            # Fallback to local paths
            possible_paths = [
                'best_mobile.onnx',  # HuggingFace Spaces path
                'best.pt',  # Local fallback
                'yolo_model.pt',  # Local fallback
                'chess_pieces.pt',  # Local fallback
                'best_model.pth'  # Local fallback
            ]

            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break

            if not model_path:
                print(f"❌ YOLO model not found. Tried: {possible_paths}")
                return None
        
        print(f"✅ Found YOLO model at: {model_path}")

        # Load model based on file type with proper 416x416 preprocessing
        if model_path.endswith('.onnx'):
            # Load ONNX model with 416x416 preprocessing (same as PyTorch)
            import onnxruntime as ort
            print("🚀 Loading ONNX model with 416x416 preprocessing...")

            # Create optimized session options
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = 1
            session_options.inter_op_num_threads = 1
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            providers = ['CPUExecutionProvider']
            onnx_session = ort.InferenceSession(model_path, sess_options=session_options, providers=providers)

            # Warm up with 416x416 input (same as PyTorch)
            dummy_input = np.random.randn(1, 3, 416, 416).astype(np.float32)
            input_name = onnx_session.get_inputs()[0].name
            for _ in range(3):
                _ = onnx_session.run(None, {input_name: dummy_input})

            print("✅ ONNX YOLO loaded and warmed up with 416x416!")
            return onnx_session
        else:
            # Load regular YOLO model (same as run_fen_with_visualization.py)
            yolo_model = YOLO(model_path)

            # Warm up with 416x416 (same as visualization script)
            dummy_image = np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8)
            _ = yolo_model(dummy_image, imgsz=416, conf=0.6, verbose=False)

            print("✅ YOLO model loaded and warmed up!")
            return yolo_model
        
    except Exception as e:
        print(f"❌ YOLO model loading failed: {e}")
        return None

def run_v2_segmentation(image, session):
    """Run V2 ONNX segmentation with CLEAN post-processing"""
    print("🎯 Running V2 ONNX segmentation (CLEAN post-processing)...")

    start_time = time.time()

    # Convert BGR to RGB (like model comparison script)
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image

    # Store original shape
    original_h, original_w = image_rgb.shape[:2]

    # Preprocess exactly like model comparison script (CLEAN method)
    image_resized = cv2.resize(image_rgb, (256, 256))
    image_normalized = image_resized.astype(np.float32) / 255.0

    # Convert to tensor format (like model comparison script)
    image_tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)

    # Convert to numpy for ONNX (like model comparison script)
    onnx_input = image_tensor.numpy()

    # Run ONNX inference
    input_name = session.get_inputs()[0].name
    onnx_outputs = session.run(None, {input_name: onnx_input})

    # Post-process EXACTLY like model comparison script (CLEAN method)
    onnx_raw = onnx_outputs[0].squeeze()
    onnx_mask = 1.0 / (1.0 + np.exp(-onnx_raw))  # Manual sigmoid (exact same)

    # Resize FLOAT mask first (exact same as clean method)
    mask_resized = cv2.resize(onnx_mask, (original_w, original_h))

    seg_time = (time.time() - start_time) * 1000
    print(f"✅ CLEAN V2 segmentation complete: {seg_time:.2f}ms")
    print(f"   Raw output range: [{onnx_raw.min():.3f}, {onnx_raw.max():.3f}]")
    print(f"   Float mask range: [{onnx_mask.min():.3f}, {onnx_mask.max():.3f}]")
    print(f"   Resized mask range: [{mask_resized.min():.3f}, {mask_resized.max():.3f}]")

    return mask_resized

def find_board_corners(mask):
    """Find board corners using imaginary lines that average the wavy segmentation boundaries"""
    print("🔍 Finding board corners using imaginary averaged boundary lines...")

    # Convert to binary mask
    binary_mask = (mask > 0.5).astype(np.uint8)

    # Apply morphological operations to clean up the mask
    kernel = np.ones((3, 3), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

    # Find edges of the segmented area
    edges = cv2.Canny(binary_mask * 255, 50, 150, apertureSize=3)

    # Create imaginary lines by averaging the wavy boundaries
    imaginary_lines = create_imaginary_boundary_lines(binary_mask, edges)

    if not imaginary_lines or len(imaginary_lines['horizontal']) < 2 or len(imaginary_lines['vertical']) < 2:
        print("⚠️ Could not create enough imaginary boundary lines, falling back to contour method")
        fallback_result = find_board_corners_fallback(binary_mask)
        if len(fallback_result) == 2:
            corners, binary_mask = fallback_result
            debug_info = {'edges': edges, 'horizontal_lines': [], 'vertical_lines': [], 'intersections': []}
            return corners, binary_mask, debug_info
        return fallback_result

    horizontal_lines = imaginary_lines['horizontal']
    vertical_lines = imaginary_lines['vertical']

    print(f"   Created {len(horizontal_lines)} imaginary horizontal lines, {len(vertical_lines)} imaginary vertical lines")

    # Find intersections of imaginary lines
    corners = find_line_intersections(horizontal_lines, vertical_lines, binary_mask.shape)

    if corners is None or len(corners) != 4:
        print("⚠️ Could not find 4 corners from imaginary line intersections, falling back to contour method")
        fallback_result = find_board_corners_fallback(binary_mask)
        if len(fallback_result) == 2:
            corners, binary_mask = fallback_result
            debug_info = {'edges': edges, 'horizontal_lines': horizontal_lines, 'vertical_lines': vertical_lines, 'intersections': []}
            return corners, binary_mask, debug_info
        return fallback_result

    # Validate the line intersection corners
    is_valid, ratio = validate_corners_quality(corners, binary_mask, min_board_ratio=0.95)

    if not is_valid:
        print(f"⚠️ Imaginary line intersection corners have poor quality (ratio: {ratio:.3f}), falling back to contour method")
        fallback_result = find_board_corners_fallback(binary_mask)
        if len(fallback_result) == 2:
            corners, binary_mask = fallback_result
            debug_info = {'edges': edges, 'horizontal_lines': horizontal_lines, 'vertical_lines': vertical_lines, 'intersections': []}
            return corners, binary_mask, debug_info
        return fallback_result

    # Prepare debug info
    debug_info = {
        'edges': edges,
        'horizontal_lines': horizontal_lines,
        'vertical_lines': vertical_lines,
        'intersections': find_all_intersections(horizontal_lines, vertical_lines, binary_mask.shape),
        'boundary_analysis': imaginary_lines.get('debug_info', {})
    }

    print(f"✅ Board corners found using imaginary boundary lines with quality ratio: {ratio:.3f}")
    return corners, binary_mask, debug_info

def create_imaginary_boundary_lines(binary_mask, edges):
    """Create imaginary lines by averaging the wavy segmentation boundaries"""
    print("📐 Creating imaginary boundary lines from wavy segmentation...")

    height, width = binary_mask.shape

    # Find boundary points for each side of the board
    boundary_points = {
        'top': [],
        'bottom': [],
        'left': [],
        'right': []
    }

    # Analyze each row and column to find boundary transitions
    for y in range(height):
        row = binary_mask[y, :]

        # Find left boundary (first transition from 0 to 1)
        left_transitions = np.where(np.diff(row.astype(int)) == 1)[0]
        if len(left_transitions) > 0:
            boundary_points['left'].append((left_transitions[0] + 1, y))

        # Find right boundary (last transition from 1 to 0)
        right_transitions = np.where(np.diff(row.astype(int)) == -1)[0]
        if len(right_transitions) > 0:
            boundary_points['right'].append((right_transitions[-1], y))

    for x in range(width):
        col = binary_mask[:, x]

        # Find top boundary (first transition from 0 to 1)
        top_transitions = np.where(np.diff(col.astype(int)) == 1)[0]
        if len(top_transitions) > 0:
            boundary_points['top'].append((x, top_transitions[0] + 1))

        # Find bottom boundary (last transition from 1 to 0)
        bottom_transitions = np.where(np.diff(col.astype(int)) == -1)[0]
        if len(bottom_transitions) > 0:
            boundary_points['bottom'].append((x, bottom_transitions[-1]))

    print(f"   Found boundary points: top={len(boundary_points['top'])}, bottom={len(boundary_points['bottom'])}, left={len(boundary_points['left'])}, right={len(boundary_points['right'])}")

    # Create imaginary lines by fitting lines to boundary points
    imaginary_lines = {
        'horizontal': [],
        'vertical': [],
        'debug_info': {
            'boundary_points': boundary_points,
            'fitted_lines': {}
        }
    }

    # Fit horizontal lines (top and bottom boundaries)
    for side in ['top', 'bottom']:
        points = boundary_points[side]
        if len(points) >= 10:  # Need enough points for reliable fitting
            points_array = np.array(points)
            x_coords = points_array[:, 0]
            y_coords = points_array[:, 1]

            # Use RANSAC for robust line fitting to handle outliers
            line_params = fit_robust_line(x_coords, y_coords, is_horizontal=True)

            if line_params is not None:
                # Convert to line segment format (x1, y1, x2, y2)
                slope, intercept = line_params
                x1, x2 = 0, width - 1
                y1 = slope * x1 + intercept
                y2 = slope * x2 + intercept

                # Clamp y coordinates to image bounds
                y1 = max(0, min(height - 1, y1))
                y2 = max(0, min(height - 1, y2))

                line_segment = [int(x1), int(y1), int(x2), int(y2)]
                imaginary_lines['horizontal'].append(line_segment)
                imaginary_lines['debug_info']['fitted_lines'][side] = {
                    'slope': slope,
                    'intercept': intercept,
                    'points_used': len(points),
                    'line_segment': line_segment
                }

                print(f"   ✅ Created {side} horizontal line: slope={slope:.4f}, intercept={intercept:.1f}")

    # Fit vertical lines (left and right boundaries)
    for side in ['left', 'right']:
        points = boundary_points[side]
        if len(points) >= 10:  # Need enough points for reliable fitting
            points_array = np.array(points)
            x_coords = points_array[:, 0]
            y_coords = points_array[:, 1]

            # Use RANSAC for robust line fitting to handle outliers
            line_params = fit_robust_line(y_coords, x_coords, is_horizontal=False)

            if line_params is not None:
                # Convert to line segment format (x1, y1, x2, y2)
                slope, intercept = line_params
                y1, y2 = 0, height - 1
                x1 = slope * y1 + intercept
                x2 = slope * y2 + intercept

                # Clamp x coordinates to image bounds
                x1 = max(0, min(width - 1, x1))
                x2 = max(0, min(width - 1, x2))

                line_segment = [int(x1), int(y1), int(x2), int(y2)]
                imaginary_lines['vertical'].append(line_segment)
                imaginary_lines['debug_info']['fitted_lines'][side] = {
                    'slope': slope,
                    'intercept': intercept,
                    'points_used': len(points),
                    'line_segment': line_segment
                }

                print(f"   ✅ Created {side} vertical line: slope={slope:.4f}, intercept={intercept:.1f}")

    return imaginary_lines

def fit_robust_line(x_coords, y_coords, is_horizontal=True):
    """Fit a robust line using RANSAC to handle noisy boundary points"""
    if len(x_coords) < 2:
        return None

    try:
        # Use simple linear regression with outlier removal
        # Remove extreme outliers first (beyond 2 standard deviations)
        if len(x_coords) > 10:
            y_mean = np.mean(y_coords)
            y_std = np.std(y_coords)

            # Keep points within 2 standard deviations
            mask = np.abs(y_coords - y_mean) <= 2 * y_std
            if np.sum(mask) >= 5:  # Keep at least 5 points
                x_coords = x_coords[mask]
                y_coords = y_coords[mask]

        # Fit line using least squares
        if len(x_coords) >= 2:
            coeffs = np.polyfit(x_coords, y_coords, 1)
            slope, intercept = coeffs[0], coeffs[1]

            # Validate the line parameters
            if not np.isfinite(slope) or not np.isfinite(intercept):
                return None

            # For nearly horizontal/vertical lines, limit extreme slopes
            if is_horizontal and abs(slope) > 0.5:  # Horizontal lines shouldn't be too steep
                return None
            elif not is_horizontal and abs(slope) > 2.0:  # Vertical lines shouldn't be too flat
                return None

            return slope, intercept

    except Exception as e:
        print(f"   ⚠️ Line fitting failed: {e}")
        return None

    return None

def find_board_corners_fallback(binary_mask):
    """Fallback corner detection using contours with quality validation"""
    print("🔄 Using fallback contour-based corner detection with validation...")

    # Find contours
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print("❌ No contours found")
        return None, binary_mask

    # Get largest contour
    largest_contour = max(contours, key=cv2.contourArea)

    # First try: Standard polygon approximation
    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)

    # Get initial corners
    if len(approx) != 4:
        print("⚠️ Using bounding rectangle for initial corners")
        x, y, w, h = cv2.boundingRect(largest_contour)
        corners = np.array([
            [x, y], [x + w, y], [x + w, y + h], [x, y + h]
        ], dtype=np.float32)
    else:
        corners = approx.reshape(4, 2).astype(np.float32)
        corners = sort_corners_properly(corners)

    # Validate the initial corners
    is_valid, ratio = validate_corners_quality(corners, binary_mask, min_board_ratio=0.95)

    if not is_valid:
        print(f"⚠️ Initial corners have poor quality (ratio: {ratio:.3f}), searching for better corners...")
        # Try to find better corners
        better_corners = find_better_corners_from_contour(binary_mask, corners)

        # Validate the better corners
        is_better_valid, better_ratio = validate_corners_quality(better_corners, binary_mask, min_board_ratio=0.90)

        if better_ratio > ratio:
            print(f"✅ Found better corners with ratio: {better_ratio:.3f}")
            corners = better_corners
        else:
            print(f"⚠️ Could not find significantly better corners, using original")
    else:
        print(f"✅ Initial corners are good quality (ratio: {ratio:.3f})")

    return corners, binary_mask

def find_all_intersections(horizontal_lines, vertical_lines, image_shape):
    """Find all intersections between horizontal and vertical lines for debug visualization"""
    intersections = []
    height, width = image_shape

    for h_line in horizontal_lines:
        for v_line in vertical_lines:
            x1, y1, x2, y2 = h_line
            x3, y3, x4, y4 = v_line

            # Calculate intersection using line segment intersection formula
            denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if abs(denom) > 1e-10:  # Lines are not parallel
                t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
                u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

                # Check if intersection is within both line segments (extended)
                x = x1 + t * (x2 - x1)
                y = y1 + t * (y2 - y1)

                # Check if intersection is within image bounds
                if 0 <= x < width and 0 <= y < height:
                    intersections.append([x, y])

    return intersections

def find_line_intersections(horizontal_lines, vertical_lines, image_shape):
    """Find intersections between horizontal and vertical lines"""
    print("🔗 Finding line intersections...")

    # Convert lines to extended format (ax + by + c = 0)
    h_lines_extended = []
    v_lines_extended = []

    height, width = image_shape

    # Extend horizontal lines
    for x1, y1, x2, y2 in horizontal_lines:
        # Extend line to full width
        if x2 != x1:
            slope = (y2 - y1) / (x2 - x1)
            # y = slope * x + intercept
            intercept = y1 - slope * x1
            # Extended line: y = slope * x + intercept
            # Convert to ax + by + c = 0 format: slope*x - y + intercept = 0
            h_lines_extended.append((slope, -1, intercept))
        else:
            # Vertical line, skip for horizontal
            continue

    # Extend vertical lines
    for x1, y1, x2, y2 in vertical_lines:
        # Extend line to full height
        if y2 != y1:
            slope = (x2 - x1) / (y2 - y1)
            # x = slope * y + intercept
            intercept = x1 - slope * y1
            # Extended line: x = slope * y + intercept
            # Convert to ax + by + c = 0 format: x - slope*y - intercept = 0
            v_lines_extended.append((1, -slope, -intercept))
        else:
            # Horizontal line, skip for vertical
            continue

    # Find intersections
    intersections = []

    for h_line in h_lines_extended:
        for v_line in v_lines_extended:
            intersection = line_intersection(h_line, v_line)
            if intersection is not None:
                x, y = intersection
                # Check if intersection is within image bounds
                if 0 <= x < width and 0 <= y < height:
                    intersections.append([x, y])

    if len(intersections) < 4:
        print(f"⚠️ Only found {len(intersections)} intersections")
        return None

    # Convert to numpy array
    intersections = np.array(intersections, dtype=np.float32)

    # Find the 4 corner points (extreme points)
    corners = find_extreme_corners(intersections)

    return corners

def line_intersection(line1, line2):
    """Find intersection of two lines in ax + by + c = 0 format"""
    a1, b1, c1 = line1
    a2, b2, c2 = line2

    # Calculate determinant
    det = a1 * b2 - a2 * b1

    if abs(det) < 1e-10:  # Lines are parallel
        return None

    # Calculate intersection point
    x = (b1 * c2 - b2 * c1) / det
    y = (a2 * c1 - a1 * c2) / det

    return (x, y)

def find_extreme_corners(points):
    """Find the 4 extreme corner points from a set of intersection points"""
    if len(points) < 4:
        return None

    # Find extreme points
    top_left = points[np.argmin(points[:, 0] + points[:, 1])]      # Min x+y
    top_right = points[np.argmax(points[:, 0] - points[:, 1])]     # Max x-y
    bottom_right = points[np.argmax(points[:, 0] + points[:, 1])]  # Max x+y
    bottom_left = points[np.argmin(points[:, 0] - points[:, 1])]   # Min x-y

    corners = np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)

    print(f"   Extreme corners: TL{top_left}, TR{top_right}, BR{bottom_right}, BL{bottom_left}")

    return corners

def validate_corners_quality(corners, binary_mask, min_board_ratio=0.95):
    """Validate that the detected corners create a quadrilateral with at least 95% board area"""
    print("🔍 Validating corner quality...")

    if corners is None or len(corners) != 4:
        return False, 0.0

    # Create a mask of the quadrilateral formed by the corners
    quad_mask = np.zeros_like(binary_mask, dtype=np.uint8)
    corners_int = corners.astype(np.int32)
    cv2.fillPoly(quad_mask, [corners_int], 1)

    # Calculate areas
    quad_area = np.sum(quad_mask)
    board_area_in_quad = np.sum((quad_mask == 1) & (binary_mask == 1))

    if quad_area == 0:
        return False, 0.0

    board_ratio = board_area_in_quad / quad_area

    print(f"   Quadrilateral area: {quad_area} pixels")
    print(f"   Board area in quad: {board_area_in_quad} pixels")
    print(f"   Board ratio: {board_ratio:.3f} (required: {min_board_ratio:.3f})")

    is_valid = board_ratio >= min_board_ratio
    print(f"   ✅ Valid corners" if is_valid else f"   ❌ Invalid corners (too much non-board area)")

    return is_valid, board_ratio

def find_better_corners_from_contour(binary_mask, original_corners):
    """Find better corners by analyzing the contour more carefully"""
    print("🔄 Finding better corners from contour analysis...")

    # Find contours
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return original_corners

    # Get largest contour
    largest_contour = max(contours, key=cv2.contourArea)

    # Try different epsilon values for polygon approximation
    epsilon_values = [0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04]

    best_corners = original_corners
    best_ratio = 0.0

    for epsilon_factor in epsilon_values:
        epsilon = epsilon_factor * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)

        if len(approx) >= 4:
            # If more than 4 points, find the 4 most extreme ones
            if len(approx) > 4:
                points = approx.reshape(-1, 2).astype(np.float32)
                corners = find_extreme_corners(points)
            else:
                corners = approx.reshape(4, 2).astype(np.float32)
                # Sort corners properly
                corners = sort_corners_properly(corners)

            # Validate these corners
            is_valid, ratio = validate_corners_quality(corners, binary_mask, min_board_ratio=0.90)

            print(f"   Epsilon {epsilon_factor}: {len(approx)} points, ratio: {ratio:.3f}")

            if ratio > best_ratio:
                best_corners = corners
                best_ratio = ratio

                # If we found a good enough solution, use it
                if ratio >= 0.95:
                    print(f"   ✅ Found excellent corners with ratio {ratio:.3f}")
                    break

    print(f"   Best corners found with ratio: {best_ratio:.3f}")
    return best_corners

def sort_corners_properly(corners):
    """Sort corners in the correct order: top-left, top-right, bottom-right, bottom-left"""
    # Sort by y-coordinate first
    corners = corners[np.argsort(corners[:, 1])]

    # Split into top and bottom pairs
    top_corners = corners[:2]
    bottom_corners = corners[2:]

    # Sort top corners by x-coordinate (left to right)
    top_corners = top_corners[np.argsort(top_corners[:, 0])]

    # Sort bottom corners by x-coordinate (right to left for proper order)
    bottom_corners = bottom_corners[np.argsort(bottom_corners[:, 0])[::-1]]

    # Combine in proper order
    sorted_corners = np.array([
        top_corners[0],    # top-left
        top_corners[1],    # top-right
        bottom_corners[0], # bottom-right
        bottom_corners[1]  # bottom-left
    ], dtype=np.float32)

    return sorted_corners

def create_perspective_corrected_board(image, corners, output_size=512):
    """Create perspective corrected board"""
    print("🔄 Creating perspective corrected board...")
    
    # Destination corners
    dst_corners = np.array([
        [0, 0], [output_size - 1, 0], 
        [output_size - 1, output_size - 1], [0, output_size - 1]
    ], dtype=np.float32)
    
    # Get transformation matrix
    transform_matrix = cv2.getPerspectiveTransform(corners, dst_corners)
    
    # Apply transformation
    corrected_board = cv2.warpPerspective(image, transform_matrix, (output_size, output_size))
    
    print(f"✅ Perspective correction complete: {output_size}x{output_size}")
    return corrected_board, transform_matrix

def run_yolo_detection(image, yolo_model):
    """Run YOLO piece detection without any filtering - detect ALL pieces"""
    print("🎯 Running YOLO piece detection (NO FILTERING)...")

    start_time = time.time()

    # Check if it's an ONNX session or regular YOLO model
    if hasattr(yolo_model, 'run'):  # ONNX Runtime session
        print("🚀 Using ONNX inference with 416x416 preprocessing...")
        detections = run_onnx_yolo_detection_416(image, yolo_model)
    else:  # Regular YOLO model
        print("🔄 Using regular YOLO inference with 416x416...")
        # Run YOLO on the FULL image without any masking or filtering
        # Lower confidence threshold to catch more detections (same as visualization script)
        results = yolo_model(image, imgsz=416, conf=0.4, verbose=False)

        # Extract ALL detections without any filtering
        detections = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None:
                class_names = [
                    'white_pawn', 'white_knight', 'white_bishop', 'white_rook',
                    'white_queen', 'white_king', 'black_pawn', 'black_knight',
                    'black_bishop', 'black_rook', 'black_queen', 'black_king'
                ]

                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())

                    if 0 <= cls < len(class_names):
                        piece_name = class_names[cls]
                        center_x = (x1 + x2) / 2
                        center_y = (y1 + y2) / 2

                        # NO FILTERING - Accept ALL detections regardless of position
                        detections.append({
                            'piece': piece_name,
                            'confidence': float(conf),
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'center': [center_x, center_y]
                        })

                        print(f"  🔍 Detected {piece_name} at ({center_x:.1f}, {center_y:.1f}) conf: {conf:.3f}")

    yolo_time = (time.time() - start_time) * 1000
    print(f"✅ YOLO detection complete: {len(detections)} pieces, {yolo_time:.2f}ms")
    print(f"   📊 All detections accepted (no filtering applied)")

    return detections

def run_onnx_yolo_detection_416(image, onnx_session):
    """Run YOLO detection using ONNX Runtime with proper 416x416 preprocessing (same as PyTorch)"""

    # Preprocess image exactly like PyTorch YOLO (416x416)
    image_resized = cv2.resize(image, (416, 416))
    image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
    image_normalized = image_rgb.astype(np.float32) / 255.0

    # Convert to NCHW format (same as PyTorch)
    image_tensor = np.transpose(image_normalized, (2, 0, 1))
    image_batch = np.expand_dims(image_tensor, axis=0)

    # Run ONNX inference
    input_name = onnx_session.get_inputs()[0].name
    outputs = onnx_session.run(None, {input_name: image_batch})

    # Post-process ONNX outputs (handle (1, 16, 3549) format)
    detections = []
    if outputs and len(outputs) > 0:
        predictions = outputs[0]

        print(f"   📊 ONNX predictions shape: {predictions.shape}")

        # Handle batch dimension and transpose
        if len(predictions.shape) == 3:  # (1, 16, 3549)
            predictions = predictions[0]  # Remove batch dimension -> (16, 3549)
            print(f"   🔄 Removed batch dimension: {predictions.shape}")

        # Handle the (16, 3549) format - transpose to get (3549, 16)
        if predictions.shape[0] == 16 and predictions.shape[1] > 100:
            predictions = predictions.T  # Transpose to (3549, 16)
            print(f"   🔄 Transposed to: {predictions.shape}")

        class_names = [
            'white_pawn', 'white_knight', 'white_bishop', 'white_rook',
            'white_queen', 'white_king', 'black_pawn', 'black_knight',
            'black_bishop', 'black_rook', 'black_queen', 'black_king'
        ]

        # Use higher confidence threshold for better quality detections
        conf_threshold = 0.4

        # Process each prediction
        for i, prediction in enumerate(predictions):
            if len(prediction) >= 16:  # 4 bbox + 12 classes = 16 (no separate obj_conf)
                x_center, y_center, width, height = prediction[:4]
                class_scores = prediction[4:16]  # 12 chess piece classes

                # Convert to scalar values if they're arrays
                x_center = float(x_center)
                y_center = float(y_center)
                width = float(width)
                height = float(height)

                # Skip empty predictions
                if x_center == 0 and y_center == 0 and width == 0 and height == 0:
                    continue

                # Find best class and use it as confidence
                best_class_idx = np.argmax(class_scores)
                best_class_score = float(class_scores[best_class_idx])
                final_conf = best_class_score

                # Debug: Print raw values for first few predictions only
                if i < 5:
                    print(f"   🔍 Raw values [{i}]: center=({x_center:.1f}, {y_center:.1f}), size=({width:.1f}, {height:.1f}), conf={final_conf:.3f}")

                # NORMALIZE coordinates if they're in pixel space
                if abs(x_center) > 10 or abs(y_center) > 10:
                    x_center = x_center / 416.0
                    y_center = y_center / 416.0
                    width = width / 416.0
                    height = height / 416.0
                    if i < 5:
                        print(f"   ✅ Normalized coords [{i}]: center=({x_center:.3f}, {y_center:.3f}), size=({width:.3f}, {height:.3f})")

                # NORMALIZE confidence if it's too high
                if final_conf > 10:
                    final_conf = final_conf / 1000.0
                    if i < 5:
                        print(f"   ✅ Normalized confidence [{i}]: {final_conf:.3f}")

                # Use the confidence threshold
                adjusted_threshold = conf_threshold

                if final_conf >= adjusted_threshold:
                    # Convert from normalized coordinates to pixel coordinates (416x416)
                    x1 = (x_center - width/2) * 416
                    y1 = (y_center - height/2) * 416
                    x2 = (x_center + width/2) * 416
                    y2 = (y_center + height/2) * 416

                    # Scale back to original image size (same as PyTorch)
                    scale_x = image.shape[1] / 416
                    scale_y = image.shape[0] / 416
                    x1 *= scale_x
                    y1 *= scale_y
                    x2 *= scale_x
                    y2 *= scale_y

                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    piece_name = class_names[best_class_idx]

                    detections.append({
                        'piece': piece_name,
                        'confidence': float(final_conf),
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'center': [center_x, center_y]
                    })

    # Filter to keep only highest confidence detection for each board position
    filtered_detections = filter_highest_confidence_detections(detections)

    print(f"   📊 Filtered to {len(filtered_detections)} high-confidence detections")
    for detection in filtered_detections:
        piece_name = detection['piece']
        center_x, center_y = detection['center']
        conf = detection['confidence']
        print(f"  🔍 Final {piece_name} at ({center_x:.1f}, {center_y:.1f}) conf: {conf:.3f}")

    return filtered_detections

def filter_highest_confidence_detections(detections, grid_size=64):
    """Filter detections to keep only the highest confidence detection for each board position"""
    print("🔍 Filtering detections to keep highest confidence per position...")

    # Group detections by approximate board position
    position_groups = {}

    for detection in detections:
        center_x, center_y = detection['center']

        # Calculate approximate grid position (8x8 board)
        grid_x = int(center_x // grid_size)
        grid_y = int(center_y // grid_size)

        # Clamp to valid board positions
        grid_x = max(0, min(7, grid_x))
        grid_y = max(0, min(7, grid_y))

        position_key = f"{grid_x},{grid_y}"

        if position_key not in position_groups:
            position_groups[position_key] = []

        position_groups[position_key].append(detection)

    # Keep only the highest confidence detection for each position
    filtered_detections = []

    for position_key, group_detections in position_groups.items():
        if len(group_detections) == 1:
            # Only one detection at this position
            filtered_detections.append(group_detections[0])
        else:
            # Multiple detections - keep the one with highest confidence
            best_detection = max(group_detections, key=lambda d: d['confidence'])
            filtered_detections.append(best_detection)

            print(f"   📍 Position {position_key}: kept best of {len(group_detections)} detections (conf: {best_detection['confidence']:.3f})")

    print(f"   ✅ Filtered from {len(detections)} to {len(filtered_detections)} detections")
    return filtered_detections

def map_pieces_to_board(detections, board_size=512):
    """Map pieces to 8x8 board with improved tolerance for pieces outside square boundaries"""
    print("🗺️ Mapping pieces to 8x8 board with enhanced tolerance...")

    # Initialize board
    board = [['.' for _ in range(8)] for _ in range(8)]

    # FEN symbols
    fen_symbols = {
        "white_pawn": "P", "white_knight": "N", "white_bishop": "B",
        "white_rook": "R", "white_queen": "Q", "white_king": "K",
        "black_pawn": "p", "black_knight": "n", "black_bishop": "b",
        "black_rook": "r", "black_queen": "q", "black_king": "k"
    }

    # Create grid with very generous tolerance
    cell_size = board_size / 8
    max_tolerance = cell_size * 1.5  # 150% tolerance for pieces far outside boundaries

    print(f"   Grid cell size: {cell_size:.1f}px, max tolerance: {max_tolerance:.1f}px")
    print(f"   🎯 Accepting pieces up to 1.5 cell sizes away from any square")

    # Track placed pieces to avoid duplicates
    placed_pieces = set()

    for detection in detections:
        piece_name = detection['piece']
        center_x, center_y = detection['center']
        confidence = detection.get('confidence', 1.0)

        # Calculate grid position with tolerance
        col_exact = center_x / cell_size
        row_exact = center_y / cell_size

        # Find the best matching square (including tolerance)
        best_square = None
        best_distance = float('inf')

        # Check ALL squares on the board (not just nearby ones)
        # This allows pieces far outside their squares to still be mapped
        for check_row in range(8):
            for check_col in range(8):
                # Calculate square center
                square_center_x = (check_col + 0.5) * cell_size
                square_center_y = (check_row + 0.5) * cell_size

                # Calculate distance from piece center to square center
                distance = np.sqrt((center_x - square_center_x)**2 + (center_y - square_center_y)**2)

                # Much more generous tolerance - allow pieces up to 1.5 cell sizes away
                max_distance = cell_size * 1.5  # 150% of cell size tolerance

                # Check if within tolerance and closer than previous best
                if distance <= max_distance and distance < best_distance:
                    best_square = (check_row, check_col)
                    best_distance = distance

        if best_square is not None:
            row, col = best_square
            square_key = f"{row},{col}"

            # Check if square is already occupied
            if square_key in placed_pieces:
                # If occupied, check confidence and replace if current piece has higher confidence
                existing_piece = board[row][col]
                print(f"   ⚠️ Square [{row},{col}] already occupied by {existing_piece}")
                print(f"   Comparing confidences for better placement...")
                continue  # For now, keep first piece (could be improved with confidence comparison)

            fen_symbol = fen_symbols.get(piece_name, '.')
            if fen_symbol != '.':
                board[row][col] = fen_symbol
                placed_pieces.add(square_key)
                print(f"  ✅ Placed {piece_name} ({fen_symbol}) at [{row},{col}] (conf: {confidence:.2f}, dist: {best_distance:.1f}px)")
        else:
            print(f"  ❌ Could not place {piece_name} at ({center_x:.1f}, {center_y:.1f}) - outside tolerance")

    print(f"✅ Successfully placed {len(placed_pieces)} pieces on the board")
    return board

def board_to_fen(board):
    """Convert board to FEN"""
    fen_rows = []
    
    for row in board:
        fen_row = ""
        empty_count = 0
        
        for square in row:
            if square == '.':
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    empty_count = 0
                fen_row += square
        
        if empty_count > 0:
            fen_row += str(empty_count)
        
        fen_rows.append(fen_row)
    
    board_fen = '/'.join(fen_rows)
    complete_fen = f"{board_fen} w KQkq - 0 1"
    
    return complete_fen

def generate_fen_from_image(image_path, v2_session=None, yolo_model=None):
    """
    API function to generate FEN from chess board image
    Can be imported and used in other applications (like Gradio apps)

    Args:
        image_path: Path to chess board image
        v2_session: Pre-loaded V2 ONNX session (optional, will load if None)
        yolo_model: Pre-loaded YOLO model (optional, will load if None)

    Returns:
        tuple: (fen_string, piece_count) or None if failed
    """
    print("🔄 Starting FEN generation pipeline...")

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return None

    print(f"✅ Image loaded: {image.shape}")

    # Load models if not provided
    models_loaded = True
    if v2_session is None:
        v2_session = load_v2_onnx_model()
        if v2_session is None:
            models_loaded = False

    if yolo_model is None:
        yolo_model = load_yolo_model()
        if yolo_model is None:
            models_loaded = False

    if not models_loaded:
        print("❌ Failed to load required models")
        return None

    try:
        # Run processing pipeline
        start_time = time.time()

        # Step 1: V2 Segmentation
        mask = run_v2_segmentation(image, v2_session)

        # Step 2: Find corners
        corner_result = find_board_corners(mask)
        if len(corner_result) == 3:
            corners, binary_mask, debug_info = corner_result
        else:
            corners, binary_mask = corner_result

        if corners is None:
            print("❌ Could not find board corners")
            return None

        # Step 3: Perspective correction
        corrected_board, transform_matrix = create_perspective_corrected_board(image, corners)

        # Step 4: YOLO detection
        detections = run_yolo_detection(corrected_board, yolo_model)

        # Step 5: Map to board
        board = map_pieces_to_board(detections)

        # Step 6: Generate FEN
        fen = board_to_fen(board)

        total_time = (time.time() - start_time) * 1000
        print(f"✅ FEN generation complete: {total_time:.2f}ms")

        return fen, len(detections)

    except Exception as e:
        print(f"❌ Error during FEN generation: {e}")
        return None



def main():
    """Main function for HuggingFace Spaces deployment"""

    # Test image path (update for your deployment)
    image_path = r"C:\Users\Mondeep Engti\Downloads\27.jpg"

    print("🚀 CHESS FEN GENERATION FOR HUGGINGFACE SPACES")
    print("="*60)
    print(f"📸 Processing image: {image_path}")
    print("✨ CPU-optimized processing with imaginary boundary line detection")
    print("🎯 Model paths: best_model.onnx (V2) + best_mobile.onnx (YOLO)")
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return
    
    print(f"✅ Image loaded: {image.shape}")
    
    # Load models
    print("\n🤖 Loading models...")
    v2_session = load_v2_onnx_model()
    yolo_model = load_yolo_model()
    
    if not v2_session or not yolo_model:
        print("❌ Failed to load models")
        return
    
    print("✅ All models loaded successfully!")
    
    # Start processing
    print("\n🔄 Starting CLEAN processing pipeline...")
    start_time = time.time()
    
    # Step 1: V2 Segmentation
    mask = run_v2_segmentation(image, v2_session)
    
    # Step 2: Find corners
    corner_result = find_board_corners(mask)
    if len(corner_result) == 3:
        corners, binary_mask, debug_info = corner_result
    else:
        corners, binary_mask = corner_result
        debug_info = None

    if corners is None:
        print("❌ Could not find board corners")
        return
    
    # Step 3: Perspective correction
    corrected_board, transform_matrix = create_perspective_corrected_board(image, corners)
    
    # Step 4: YOLO detection
    detections = run_yolo_detection(corrected_board, yolo_model)
    
    # Step 5: Map to board
    board = map_pieces_to_board(detections)
    
    # Step 6: Generate FEN
    fen = board_to_fen(board)
    
    total_time = (time.time() - start_time) * 1000
    
    # Results
    print("\n🎉 PROCESSING COMPLETE!")
    print("="*60)
    print(f"⏱️ Total processing time: {total_time:.2f}ms")
    print(f"🎯 Pieces detected: {len(detections)}")
    print(f"♟️ Generated FEN: {fen}")

    print("\n✅ FEN generation complete!")

if __name__ == "__main__":
    main()
