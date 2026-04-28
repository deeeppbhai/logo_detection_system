import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import tempfile
import os

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    import av
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

# --- Page Config ---
st.set_page_config(
    page_title="Car Logo Detection",
    page_icon="🚗",
    layout="wide"
)

# --- Style ---
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6
    }
    .sidebar .sidebar-content {
        background: #ffffff
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
st.sidebar.title("Settings")

# Model configuration
model_path = st.sidebar.text_input("Model Path", value="logo_detection.pt", help="Path to your YOLOv8 model (.pt)")
confidence_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

# --- Main App ---
st.title("🚗 Car Logo Detection")
st.write("Upload an image or video to detect car logos using a custom YOLOv8 model.")

@st.cache_resource
def load_model(path):
    """Loads the YOLO model and caches it."""
    try:
        model = YOLO(path)
        return model
    except Exception as e:
        st.error(f"Error loading model from '{path}': {e}")
        return None

# Load the model
model = load_model(model_path)

if model:
    # --- Input Type ---
    input_choices = ["Image", "Video"]
    if WEBRTC_AVAILABLE:
        input_choices.append("Webcam")
    else:
        st.sidebar.warning("Webcam feature requires extra libraries. Install with: pip install streamlit-webrtc av")
        
    input_type = st.radio("Select Input Type:", tuple(input_choices))

    if input_type == "Image":
        uploaded_file = st.file_uploader("Upload an Image", type=['jpg', 'jpeg', 'png', 'bmp'])
        
        if uploaded_file is not None:
            # Read image
            image = Image.open(uploaded_file)
            st.image(image, caption='Uploaded Image')
            
            if st.button('Detect Logos'):
                with st.spinner('Detecting...'):
                    # Convert PIL image to OpenCV format (numpy array)
                    img_array = np.array(image)
                    # Convert RGB to BGR (OpenCV uses BGR)
                    img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                    
                    # Run inference
                    results = model(img_bgr, conf=confidence_threshold)
                    
                    # Plot results on image
                    res_plotted = results[0].plot()
                    
                    # Convert back to RGB for Streamlit
                    res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                    
                    # Display results
                    st.image(res_rgb, caption='Detected Logos')
                    
                    # Show raw detections
                    if len(results[0].boxes) > 0:
                        st.success(f"Found {len(results[0].boxes)} logo(s)!")
                        
                        st.subheader(" Logos Gallery")
                        cols = st.columns(min(len(results[0].boxes), 4)) 
                        
                        for idx, box in enumerate(results[0].boxes):
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            # Ensure coordinates are within image boundaries
                            x1, y1 = max(0, x1), max(0, int(y1))
                            x2, y2 = min(img_array.shape[1], x2), min(img_array.shape[0], int(y2))
                            
                            if x2 > x1 and y2 > y1:
                                crop_img = img_array[y1:y2, x1:x2]
                                cls_name = model.names[int(box.cls)]
                                conf = box.conf.item()
                                
                                col_idx = idx % 4
                                with cols[col_idx]:
                                    st.image(crop_img, caption=f"{cls_name} ({conf:.2f})")
                                
                                if (idx + 1) % 4 == 0 and idx < len(results[0].boxes) - 1:
                                    cols = st.columns(min(len(results[0].boxes) - idx - 1, 4))
                    else:
                        st.info("No logos detected.")

    elif input_type == "Video":
        uploaded_file = st.file_uploader("Upload a Video", type=['mp4', 'avi', 'mov', 'mkv'])
        
        if uploaded_file is not None:
            # Save uploaded video to a temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False) 
            tfile.write(uploaded_file.read())
            
            st.video(tfile.name)
            
            if st.button('Detect Logos (Processes an image sample)'):
                with st.spinner('Extracting and processing a frame...'):
                    # Open video
                    cap = cv2.VideoCapture(tfile.name)
                    
                    # Read a frame (e.g., halfway through the video to skip black screens)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
                    
                    ret, frame = cap.read()
                    
                    if ret:
                        # Run inference
                        results = model(frame, conf=confidence_threshold)
                        
                        # Plot results
                        res_plotted = results[0].plot()
                        res_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                        
                        st.image(res_rgb, caption='Sample Frame Detection')
                        
                        if len(results[0].boxes) > 0:
                            st.success(f"Found {len(results[0].boxes)} logo(s) in this sample frame!")
                            
                            st.subheader("✂️ Extracted Logos Gallery")
                            cols = st.columns(min(len(results[0].boxes), 4)) 
                            img_rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            for idx, box in enumerate(results[0].boxes):
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                x1, y1 = max(0, x1), max(0, int(y1))
                                x2, y2 = min(img_rgb_frame.shape[1], x2), min(img_rgb_frame.shape[0], int(y2))
                                
                                if x2 > x1 and y2 > y1:
                                    crop_img = img_rgb_frame[y1:y2, x1:x2]
                                    cls_name = model.names[int(box.cls)]
                                    conf = box.conf.item()
                                    
                                    col_idx = idx % 4
                                    with cols[col_idx]:
                                        st.image(crop_img, caption=f"{cls_name} ({conf:.2f})")
                                    
                                    if (idx + 1) % 4 == 0 and idx < len(results[0].boxes) - 1:
                                        cols = st.columns(min(len(results[0].boxes) - idx - 1, 4))
                        else:
                            st.info("No logos detected in this sample frame.")
                            
                    else:
                        st.error("Could not read frame from video.")
                    
                    cap.release()
            
            st.info("Note: Full video processing in Streamlit requires saving the output to a new file and displaying it, which can be very slow. Processing a sample frame is recommended for quick web demonstrations.")

    elif input_type == "Webcam":
        st.header("📸 Live Webcam Detection")
        st.write("Grant access to your webcam to detect car logos in real-time.")
        
        if WEBRTC_AVAILABLE:
            def video_frame_callback(frame):
                img = frame.to_ndarray(format="bgr24")
                
                # Run inference
                results = model(img, conf=confidence_threshold)
                res_plotted = results[0].plot()
                
                return av.VideoFrame.from_ndarray(res_plotted, format="bgr24")

            webrtc_ctx = webrtc_streamer(
                key="logo-detection",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=video_frame_callback,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True
            )
            
            if not webrtc_ctx.state.playing:
                st.info("Click 'START' to open your webcam and start detection.")
        else:
            st.error("Please install the required libraries for webcam support:")
            st.code("pip install streamlit-webrtc av")

else:
    st.warning("Please provide a valid YOLOv8 model path to continue.")

# --- Footer ---
st.markdown("---")
st.markdown("<div style='text-align: center; color: gray;'>Powered by Streamlit and Ultralytics YOLOv8</div>", unsafe_allow_html=True)
