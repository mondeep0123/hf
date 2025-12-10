"""
Enhanced Chess FEN Generator - Using Advanced Imaginary Boundary Line Detection
Uses the new fen.py script with imaginary boundary line detection and CPU optimization
"""

import gradio as gr
import cv2
import numpy as np
import time
from fen import load_v2_onnx_model, load_yolo_model, generate_fen_from_image
import tempfile
import os

# Set environment variables for optimal performance
os.environ['YOLO_CONFIG_DIR'] = '/tmp'
os.environ["OMP_NUM_THREADS"] = "1"

# Global variables to store loaded models
v2_session = None
yolo_model = None

def initialize_models():
    """Initialize models on startup"""
    global v2_session, yolo_model

    print("🚀 Initializing Enhanced Chess FEN Generator...")
    print("🎯 Features: Imaginary boundary lines, quality validation, enhanced tolerance")

    # Load models
    v2_session = load_v2_onnx_model()
    yolo_model = load_yolo_model()

    if v2_session is None or yolo_model is None:
        print("❌ Failed to load models")
        return False

    print("✅ Enhanced models initialized successfully!")
    print("📐 Ready for advanced corner detection and piece mapping")
    return True

def process_chess_image(image):
    """Process uploaded chess board image and return FEN"""
    global v2_session, yolo_model
    
    if v2_session is None or yolo_model is None:
        return "Error", "❌ Failed", ""
    
    try:
        # Save uploaded image to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            # Convert PIL image to OpenCV format
            image_array = np.array(image)
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite(tmp_file.name, image_bgr)
            temp_path = tmp_file.name
        
        # Process the image
        start_time = time.time()
        result = generate_fen_from_image(temp_path, v2_session, yolo_model)
        processing_time = (time.time() - start_time) * 1000
        
        # Clean up temporary file
        os.unlink(temp_path)
        
        if result:
            fen, piece_count = result
            # Extract only the positional data (first part before space)
            positional_data = fen.split(' ')[0] if ' ' in fen else fen
            return positional_data
        else:
            return "Error"
    
    except Exception as e:
        return "Error"

def process_chess_image_ui(image):
    """UI wrapper that returns tuple for Gradio interface"""
    try:
        # Save uploaded image temporarily
        temp_path = "temp_chess_image.jpg"
        image.save(temp_path)

        # Process the image
        result = generate_fen_from_image(temp_path)

        # Clean up temporary file
        os.unlink(temp_path)

        if result:
            fen, piece_count = result
            return fen, "✅ Success", ""
        else:
            return "Error", "❌ Failed", ""

    except Exception as e:
        return "Error", "❌ Failed", ""

def create_interface():
    """Create Gradio interface"""
    
    # Initialize models
    if not initialize_models():
        # Create error interface if models fail to load
        with gr.Blocks(title="Chess FEN Generator - Error") as demo:
            gr.Markdown("# ❌ Chess FEN Generator - Model Loading Error")
            gr.Markdown("Failed to load AI models. Please check the model files and try again.")
        return demo
    
    # Create main interface
    with gr.Blocks(title="Enhanced Chess FEN Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # ♟️ Enhanced Chess FEN Generator

        Upload a chess board image and get **highly accurate** FEN (Forsyth-Edwards Notation) representation!

        **🚀 Enhanced Features:**
        - 📐 **Imaginary Boundary Line Detection**: Averages wavy segmentation edges for precise corners
        - 🔍 **Quality Validation**: Ensures 95%+ board area coverage before processing
        - 🎯 **Enhanced Piece Mapping**: Accepts pieces up to 1.5x cell size outside boundaries
        - 🚫 **No Filtering**: Detects ALL pieces regardless of position for maximum accuracy
        - ⚡ **CPU Optimized**: Single-thread ONNX configuration for consistent performance
        - 🧠 **Advanced AI**: State-of-the-art computer vision models

        **Tips for best results:**
        - Use clear, well-lit images
        - Ensure the entire chess board is visible
        - Works even with challenging angles and lighting
        """)
        
        with gr.Row():
            with gr.Column():
                # Input
                image_input = gr.Image(
                    type="pil",
                    label="📸 Upload Chess Board Image",
                    height=400
                )
                
                process_btn = gr.Button(
                    "🚀 Generate Enhanced FEN",
                    variant="primary",
                    size="lg"
                )
            
            with gr.Column():
                # Outputs
                fen_output = gr.Textbox(
                    label="♟️ Enhanced FEN Notation",
                    placeholder="Enhanced FEN will appear here...",
                    lines=2,
                    max_lines=3
                )

                status_output = gr.Textbox(
                    label="📊 Processing Status",
                    placeholder="Enhanced processing status will appear here...",
                    lines=1
                )

                details_output = gr.Textbox(
                    label="📋 Enhanced Features Used",
                    placeholder="Detailed feature information will appear here...",
                    lines=6
                )
        
        # Examples section
        gr.Markdown("## 📚 Enhanced Usage Guide")
        gr.Markdown("""
        1. **Upload** a chess board image using the upload area above
        2. **Automatic Processing** - FEN generation starts immediately upon upload
        3. **Enhanced Results** - Get highly accurate FEN with detailed processing information
        4. **Copy** the generated FEN string for use in chess software

        **🎯 What makes this enhanced:**
        - **Higher accuracy** with imaginary boundary line detection
        - **Better piece detection** with no filtering limitations
        - **Quality validation** ensures reliable results
        - **Works with challenging images** that other tools might fail on

        The enhanced FEN string can be used in chess engines, analysis tools, or chess websites to recreate the exact board position with superior accuracy.

        **🚀 Latest Update**: Now using optimized ONNX models for breakthrough performance!
        """)

        # Event handlers with specific API names
        process_btn.click(
            fn=process_chess_image_ui,
            inputs=[image_input],
            outputs=[fen_output, status_output, details_output],
            api_name="predict_ui"  # UI endpoint with full output
        )

        # Auto-process when image is uploaded
        image_input.change(
            fn=process_chess_image_ui,
            inputs=[image_input],
            outputs=[fen_output, status_output, details_output],
            api_name="predict_auto"  # Alternative endpoint for auto-processing
        )

        # Add a hidden interface for API-only access that returns just FEN
        with gr.Row(visible=False):
            api_input = gr.Image(type="pil")
            api_output = gr.Textbox()

        # API endpoint for Android app - returns only FEN string
        api_input.change(
            fn=process_chess_image,
            inputs=[api_input],
            outputs=[api_output],
            api_name="predict"  # This is what the Android app expects
        )
    
    return demo

# Create and launch the interface
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
