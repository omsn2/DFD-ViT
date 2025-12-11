#------------------------------------------ IMPORTS -------------------------------------------
import os
import re
import cv2
import time
import uuid
import json
import torch
import logging
import zipfile
import traceback
import datetime
import warnings
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from flask import Blueprint


from PIL import Image
from flask import Flask, render_template, redirect, request, url_for, send_from_directory, flash
from werkzeug.utils import secure_filename
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from torch.utils.data import Dataset
from torchvision import transforms, models
from transformers import ViTForImageClassification
from matplotlib.colors import LinearSegmentedColormap
from urllib.parse import urlparse, urlunparse
import face_recognition

from models import db, User, SecurityAlert

# Set non-conflicting environment variables and suppress warnings
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

# Set matplotlib backend
import matplotlib
matplotlib.use('Agg')

# -------------------------------------------------------- CONFIG ---------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Get the absolute path for the upload folder
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Uploaded_Files')
FRAMES_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'frames')
GRAPHS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'graphs')
DATASET_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Admin', 'datasets')

# Create the folders if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)
os.makedirs(GRAPHS_FOLDER, exist_ok=True)
os.makedirs(DATASET_FOLDER, exist_ok=True)

# Ensure folders have proper permissions
os.chmod(FRAMES_FOLDER, 0o755)
os.chmod(GRAPHS_FOLDER, 0o755)
os.chmod(DATASET_FOLDER, 0o755)

video_path = ""
detectOutput = []

app = Flask("__main__", template_folder="templates", static_folder="static")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['SECRET_KEY'] = 'your-secret-key-here'  # Change this to a secure secret key
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Initialize SQLAlchemy
db.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create all database tables
with app.app_context():
    db.create_all()

# Dataset comparison accuracies
DATASET_ACCURACIES = {
    'Our Model (ViT)': 92,  #  Replace with your ViT model's accuracy
    'FaceForensics++': 85.1,
    'DeepFake Detection Challenge': 82.3,
    'DeeperForensics-1.0': 80.7,
    ' Model (ResNeXt+LSTM)': 96  # Keep the old model for comparison
}

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            return render_template('signup.html', error="Passwords do not match")

        user = User.query.filter_by(email=email).first()
        if user:
            return render_template('signup.html', error="Email already exists")

        user = User.query.filter_by(username=username).first()
        if user:
            return render_template('signup.html', error="Username already exists")

        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()

        login_user(new_user)
        return redirect(url_for('homepage'))

    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()

        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('homepage'))
        else:
            return render_template('login.html', error="Invalid email or password")

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('homepage'))

def generate_confidence_graph(pred_class, confidence):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        import os, uuid, traceback

        plt.figure(figsize=(10, 10))
        plt.style.use('dark_background')

        # Static color maps
        real_cmap = LinearSegmentedColormap.from_list('custom_real', ['#2ecc71', '#27ae60'])  # Green
        fake_cmap = LinearSegmentedColormap.from_list('custom_fake', ['#ff0000', '#cc0000'])  # Red

        # Always: [Fake %, Real %]
        confidence_fake = confidence if pred_class == "FAKE" else 100 - confidence
        confidence_real = 100 - confidence_fake
        sizes = [confidence_fake, confidence_real]

        labels = ['Fake', 'Real']
        colors = [fake_cmap(0.9), real_cmap(0.6)]

        # Static explode for better visualization (optional)
        explode = (0.05, 0.05)

        wedges, texts, autotexts = plt.pie(sizes,
                                           explode=explode,
                                           labels=labels,
                                           colors=colors,
                                           autopct='%1.1f%%',
                                           shadow=True,
                                           startangle=90,
                                           textprops={'fontsize': 14, 'color': 'black'},
                                           wedgeprops={'edgecolor': '#2c3e50', 'linewidth': 2})

        plt.setp(autotexts, size=12, weight="bold")
        plt.setp(texts, size=14, weight="bold")

        plt.title('Confidence Score',
                  pad=20,
                  fontsize=16,
                  fontweight='bold',
                  color='black')

        plt.axis('equal')
        plt.grid(True, alpha=0.1, linestyle='--')

        unique_id = str(uuid.uuid4()).split('-')[0]
        graph_filename = f'confidence_{unique_id}.png'
        graph_path = os.path.join(GRAPHS_FOLDER, graph_filename)
        plt.savefig(graph_path,
                    bbox_inches='tight',
                    dpi=300,
                    transparent=True,
                    facecolor='#ffffff')
        plt.close()

        logger.info(f"Generated confidence graph: {graph_filename}")
        return f'graphs/{graph_filename}'
    except Exception as e:
        logger.error(f"Error generating confidence graph: {str(e)}")
        traceback.print_exc()
        return None

def generate_comparison_graph(our_accuracy):
    try:
        plt.figure(figsize=(14, 8))  # Increased figure size for more labels
        plt.style.use('dark_background')

        DATASET_ACCURACIES['Our Model (ViT)'] = our_accuracy

        datasets = list(DATASET_ACCURACIES.keys())
        accuracies = list(DATASET_ACCURACIES.values())

        main_color = '#64ffda'
        secondary_colors = ['#34495e', '#2c3e50', '#2980b9', '#f44336']  # Added more colors
        colors = [main_color] + secondary_colors[:len(datasets) - 1]

        plt.gca().set_facecolor('#111d40')
        plt.gcf().set_facecolor('#111d40')

        bars = plt.bar(datasets, accuracies, color=colors)

        plt.grid(axis='y', linestyle='--', alpha=0.2, color='white')

        plt.title('Model Performance Comparison',
                 color='white',
                 pad=20,
                 fontsize=16,
                 fontweight='bold')

        plt.xlabel('Models',
                  color='white',
                  labelpad=10,
                  fontsize=12,
                  fontweight='bold')

        plt.ylabel('Accuracy (%)',
                  color='white',
                  labelpad=10,
                  fontsize=12,
                  fontweight='bold')

        plt.xticks(rotation=45,  # Increased rotation for better readability
                   ha='right',
                   color='black',
                   fontsize=10)

        plt.yticks(color='black',
                   fontsize=10)

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.1f}%',
                     ha='center',
                     va='bottom',
                     color='white',
                     fontsize=10,  # Slightly reduced font size for more labels
                     fontweight='bold',
                     bbox=dict(facecolor='#111d40',
                               edgecolor='none',
                               alpha=0.7,
                               pad=3))

        plt.box(True)
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        plt.gca().spines['left'].set_color('#34495e')
        plt.gca().spines['bottom'].set_color('#34495e')

        plt.tight_layout()
        unique_id = str(uuid.uuid4()).split('-')[0]
        graph_filename = f'comparison_{unique_id}.png'
        graph_path = os.path.join(GRAPHS_FOLDER, graph_filename)

        plt.savefig(graph_path,
                    bbox_inches='tight',
                    dpi=300,
                    transparent=True,
                    facecolor='#ffffff')
        plt.close()

        logger.info(f"Generated comparison graph: {graph_filename}")
        return f'graphs/{graph_filename}'
    except Exception as e:
        logger.error(f"Error generating comparison graph: {str(e)}")
        traceback.print_exc()
        return None

# --- Define your ViT Model ---
class Model(nn.Module):
    def __init__(self, num_classes, latent_dim=2048, lstm_layers=1, hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        model = models.resnext50_32x4d(pretrained=True)
        self.model = nn.Sequential(*list(model.children())[:-2])
        self.lstm = nn.LSTM(latent_dim, hidden_dim, lstm_layers, bidirectional)
        self.relu = nn.LeakyReLU()
        self.dp = nn.Dropout(0.4)
        self.linear1 = nn.Linear(2048, num_classes)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        batch_size, seq_length, c, h, w = x.shape
        x = x.view(batch_size * seq_length, c, h, w)
        fmap = self.model(x)
        x = self.avgpool(fmap)
        x = x.view(batch_size, seq_length, 2048)
        x_lstm, _ = self.lstm(x, None)
        return fmap, self.dp(self.linear1(x_lstm[:, -1, :]))


def extract_frames(video_path, num_frames=8):
    frames = []
    frame_paths = []
    unique_id = str(uuid.uuid4()).split('-')[0]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Error opening video file")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise Exception("Video file appears to be empty")

    interval = total_frames // num_frames
    count = 0
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0 and frame_count < num_frames:
            faces = face_recognition.face_locations(frame)
            if len(faces) == 0:
                continue

            try:
                top, right, bottom, left = faces[0]
                face_frame = frame[top:bottom, left:right, :]
                frame_path = os.path.join(FRAMES_FOLDER, f'frame_{unique_id}_{frame_count}.jpg')
                cv2.imwrite(frame_path, face_frame)
                frame_paths.append(os.path.basename(frame_path))
                frames.append(face_frame)
                frame_count += 1
                logger.info(f"Extracted frame {frame_count}: {os.path.basename(frame_path)}")
            except Exception as e:
                logger.error(f"Error processing frame {frame_count}: {str(e)}")
                continue

        count += 1
        if frame_count >= num_frames:
            break

    cap.release()

    if len(frames) == 0:
        raise Exception("No faces detected in the video")

    return frames, frame_paths


def predict(model, img, path='./'):
    with torch.no_grad():
        fmap, logits = model(img.to(device))
        logits = nn.Softmax(dim=1)(logits)
        _, prediction = torch.max(logits, 1)
        confidence = logits[:, prediction.item()].item() * 100
    return [int(prediction.item()), confidence]


class validation_dataset(Dataset):
    def __init__(self, video_names, sequence_length=60, transform=None):
        self.video_names = video_names
        self.transform = transform
        self.count = sequence_length

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        video_path = self.video_names[idx]
        frames = []
        a = int(100 / self.count)
        first_frame = np.random.randint(0, a)
        for i, frame in enumerate(self.frame_extract(video_path)):
            faces = face_recognition.face_locations(frame)
            try:
                top, right, bottom, left = faces[0]
                frame = frame[top:bottom, left:right, :]
            except:
                pass
            frame = Image.fromarray(frame)
            if self.transform:
                frame = self.transform(frame)
            frames.append(frame)
            if len(frames) == self.count:
                break
        frames_tensor = torch.stack(frames)
        frames_tensor = frames_tensor.unsqueeze(0)  # Shape: [1, seq_len, 3, H, W]
        return frames_tensor

    def frame_extract(self, path):
        vidObj = cv2.VideoCapture(path)
        success = 1
        while success:
            success, image = vidObj.read()
            if success:
                yield image


def detectFakeVideo(videoPath):
    start_time = time.time()

    try:
        model = Model(num_classes=2).to(device)
        model.load_state_dict(torch.load('E:/DFD-ViT/Vit_model.pt', map_location=device))
        model.eval()

        transform = transforms.Compose([
            transforms.Resize((112, 112)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


        video_dataset = validation_dataset([videoPath], sequence_length=20, transform=transform)
        frames = video_dataset[0]

        if frames.shape[1] == 0:
            raise Exception("No frames extracted.")

        prediction = predict(model, frames)
        processing_time = time.time() - start_time

        # Optional: handle security alerts if using a web interface
        # if prediction[0] == 0 and current_user.is_authenticated:
        #     create_security_alert(...)

        return prediction, processing_time

    except Exception as e:
        logger.error(f"Error in detectFakeVideo: {str(e)}")
        traceback.print_exc()
        raise


#------------------------------------- Image Detection ---------------------------------
# utils/detection.py
def load_vit_model():
    model = ViTForImageClassification.from_pretrained("ashish-001/deepfake-detection-using-ViT")
    model.eval()
    return model

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def predict_vit(model, img):
    """
    model: Args
    """
    try:
        with torch.no_grad():
            outputs = model(img)  # Get the output from the model
            logits = outputs.logits  # Extract logits from ImageClassifierOutput
            probabilities = F.softmax(logits, dim=1)
            # Average probabilities across all frames
            avg_probabilities = probabilities.mean(dim=0)
            confidence, predicted_class = torch.max(avg_probabilities, 0)
            confidence_value = confidence.item() * 100
            logger.info(f'Prediction confidence: {confidence_value}%')
            return [int(predicted_class.item()), confidence_value]
    except Exception as e:
        logger.error(f"Error during ViT prediction: {str(e)}")
        traceback.print_exc()
        raise
    
def detectFakeImage(imagePath):
    start_time = time.time()
    try:
        model = load_vit_model()
        transform = get_transform()

        image = Image.open(imagePath).convert("RGB")
        input_tensor = transform(image).unsqueeze(0)  # shape: [1, 3, 224, 224]

        # from yourapp.vit_predictor import predict_vit  # update to your actual path
        prediction = predict_vit(model, input_tensor)

        processing_time = time.time() - start_time

        if prediction[0] == 0 and current_user.is_authenticated:
            create_security_alert(
                user_id=current_user.id,
                alert_type='deepfake',
                severity='high',
                title="Deepfake Image Detected",
                description=f"Detected potential deepfake image with {prediction[1]}% confidence.",
                source=imagePath,
                confidence=prediction[1] / 100,
                evidence=json.dumps({
                    'prediction': prediction,
                    'processing_time': processing_time,
                    'image_path': imagePath
                }, indent=2)
            )

        return prediction, processing_time
    except Exception as e:
        logger.error(f"Error in detectFakeImage: {str(e)}")
        traceback.print_exc()
        raise

def get_datasets():
    datasets = []
    for item in os.listdir(DATASET_FOLDER):
        if item.endswith('.zip'):
            path = os.path.join(DATASET_FOLDER, item)
            stats = os.stat(path)
            datasets.append({
                'name': item,
                'size': stats.st_size,
                'upload_date': datetime.datetime.fromtimestamp(stats.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
            })
    return datasets

detect_bp = Blueprint("detect", __name__) # type: ignore


@detect_bp.route('/detect-image', methods=['GET', 'POST'])
def detect_image():
    if request.method == 'POST':
        if 'image' not in request.files:
            flash("No image uploaded", "error")
            return redirect(request.url)

        image = request.files['image']
        if image.filename == '':
            flash("No selected image", "error")
            return redirect(request.url)

        filename = secure_filename(image.filename)
        file_ext = os.path.splitext(filename)[1]
        if file_ext.lower() not in ['.jpg', '.jpeg', '.png']:
            flash("Unsupported image format", "error")
            return redirect(request.url)

        save_path = os.path.join('static/uploads', f"{uuid.uuid4().hex}{file_ext}")
        image.save(save_path)

        try:
            prediction, processing_time = detectFakeImage(save_path)
            result_data = {
                'output': "Fake" if prediction[0] == 0 else "Real",
                'confidence': prediction[1],
                'processing_time': round(processing_time, 2),
                'image_path': save_path
            }
            return render_template("detect-image.html", data=result_data)
        except Exception as e:
            flash("An error occurred during detection", "error")
            return redirect(request.url)

    return render_template("detect-image.html")

# ------------------------------------------- OTHER CODE --------------------------------------------

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

@app.route('/')
def homepage():
    return render_template('home.html')


@app.route('/detect', methods=['GET', 'POST'])
@login_required
def detect():
    if request.method == 'GET':
        return render_template('detect.html')

    if 'video' not in request.files:
        return render_template('detect.html', error="No video file uploaded")

    video = request.files['video']
    if video.filename == '':
        return render_template('detect.html', error="No video file selected")

    if not video.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        return render_template('detect.html', error="Invalid file format. Please upload MP4, AVI, or MOV files.")

    video_filename = secure_filename(video.filename)
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_filename)
    video.save(video_path)

    try:
        from blockchain.hash_utils import compute_file_hash
        from blockchain.ipfs_utils import upload_to_ipfs
        from blockchain.blockchain_utils import (
            check_record_exists, get_record, add_record
        )

        video_hash = compute_file_hash(video_path)

        # --- CASE 1: Already Exists on Blockchain ---
        if check_record_exists(video_hash):
            record = get_record(video_hash)
            output = record[1]
            confidence = record[2]
            ipfs_cid = record[0]
            processing_time = 0  # Already known
            logger.info(f"Blockchain hit for hash {video_hash}. IPFS CID: {ipfs_cid}")
        else:
            # --- CASE 2: New File - Detect + Upload + Store ---
            logger.info(f"Blockchain miss. Running detection for: {video_filename}")

            frames, frame_paths = extract_frames(video_path)

            if not frames:
                raise Exception("No frames could be extracted from the video")

            prediction, processing_time = detectFakeVideo(video_path)
            output = "FAKE" if prediction[0] == 0 else "REAL"
            confidence = prediction[1]

            # Upload to IPFS
            ipfs_cid = upload_to_ipfs(video_path)

            # Save to blockchain
            add_record(video_hash, ipfs_cid, output, int(confidence), current_user.email)

        # Generate graphs
        confidence_image = generate_confidence_graph(output, confidence)
        comparison_image = generate_comparison_graph(confidence)

        if not confidence_image or not comparison_image:
            raise Exception("Graph generation failed")

        data = {
            'output': output,
            'confidence': confidence,
            'frames': frame_paths if 'frame_paths' in locals() else [],
            'processing_time': round(processing_time, 2),
            'confidence_image': confidence_image,
            'comparison_image': comparison_image,
            'ipfs_cid': ipfs_cid,
            'video_hash': video_hash
        }

        logger.info(f"Deepfake analysis complete: {data}")
        # data = json.dumps(data)

        os.remove(video_path)
        return render_template('detect.html', data=data)

    except Exception as e:
        if os.path.exists(video_path):
            os.remove(video_path)
        error_msg = str(e)
        logger.error(f"Error processing video: {error_msg}")
        traceback.print_exc()
        return render_template('detect.html', error=f"Error processing video: {error_msg}")
    
    
@app.route('/detect_phishing_route', methods=['GET', 'POST'])
@login_required
def detect_phishing_route():
    if request.method == 'POST':
        content = request.form.get('content', '').strip()
        content_type = request.form.get('content_type', 'url')

        if not content:
            return render_template('detect_phishing.html', error="Please provide content to analyze")

        if content_type not in ['url', 'email']:
            return render_template('detect_phishing.html', error="Invalid content type")

        # Clean URL format if necessary
        if content_type == 'url':
            if not content.startswith(('http://', 'https://')):
                content = 'http://' + content
            try:
                parsed = urlparse(content)
                if not parsed.netloc:
                    raise ValueError("Invalid URL format")
                content = urlunparse(parsed)
            except Exception as e:
                logger.error(f"URL parsing error: {str(e)}")
                return render_template('detect_phishing.html', error="Invalid URL format")

        try:
            results = detect_phishing(content, content_type)
            return render_template('detect_phishing.html', results=results)
        except Exception as e:
            logger.error(f"Error in phishing detection: {str(e)}")
            return render_template('detect_phishing.html', error="Error analyzing content.")

    return render_template('detect_phishing.html')

@app.route('/privacy')
def privacy():
    return render_template('privacy.html')

@app.route('/terms')
def terms():
    return render_template('terms.html')

@app.route('/dashboard')
@login_required
def dashboard():
    # Get all alerts for the current user
    alerts = SecurityAlert.query.filter_by(user_id=current_user.id).order_by(SecurityAlert.timestamp.desc()).all()
    
    # Calculate statistics
    stats = {
        'total_alerts': len(alerts),
        'critical_alerts': len([a for a in alerts if a.severity == 'critical']),
        'pending_alerts': len([a for a in alerts if a.status in ['new', 'in_progress']])
    }
    
    return render_template('dashboard.html', alerts=alerts, stats=stats)

@app.route('/api/alerts/<int:alert_id>/status', methods=['PUT'])
@login_required
def update_alert_status(alert_id):
    try:
        # Validate request data
        if not request.is_json:
            return jsonify({'success': False, 'error': 'Request must be JSON'}), 400
        
        data = request.get_json()
        new_status = data.get('status')
        
        if not new_status:
            return jsonify({'success': False, 'error': 'Status is required'}), 400
        
        if new_status not in ['new', 'in_progress', 'resolved', 'dismissed']:
            return jsonify({'success': False, 'error': 'Invalid status value'}), 400
        
        # Get alert and validate ownership
        alert = SecurityAlert.query.get_or_404(alert_id)
        if alert.user_id != current_user.id:
            return jsonify({'success': False, 'error': 'Unauthorized access'}), 403
        
        # Validate status transition
        valid_transitions = {
            'new': ['in_progress', 'resolved', 'dismissed'],
            'in_progress': ['resolved', 'dismissed'],
            'resolved': ['in_progress'],
            'dismissed': ['in_progress']
        }
        
        if new_status not in valid_transitions.get(alert.status, []):
            return jsonify({
                'success': False, 
                'error': f'Cannot transition from {alert.status} to {new_status}'
            }), 400
        
        # Update alert status
        alert.status = new_status
        if new_status == 'resolved':
            alert.resolved_at = datetime.utcnow()
        
        try:
            db.session.commit()
            logger.info(f"Alert {alert_id} status updated to {new_status} by user {current_user.id}")
            return jsonify({'success': True})
        except Exception as e:
            db.session.rollback()
            logger.error(f"Database error updating alert status: {str(e)}")
            return jsonify({'success': False, 'error': 'Database error occurred'}), 500
            
    except Exception as e:
        logger.error(f"Error updating alert status: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/investigate/<int:alert_id>')
@login_required
def investigate_alert(alert_id):
    alert = SecurityAlert.query.get_or_404(alert_id)
    
    # Check if the alert belongs to the current user
    if alert.user_id != current_user.id:
        flash('Unauthorized access', 'error')
        return redirect(url_for('dashboard'))
    
    # Update alert status to in_progress if it's new
    if alert.status == 'new':
        alert.status = 'in_progress'
        db.session.commit()
    
    # Redirect to appropriate investigation page based on alert type
    if alert.alert_type == 'phishing':
        return redirect(url_for('detect_phishing_route'))
    elif alert.alert_type == 'deepfake':
        return redirect(url_for('detect'))
    else:
        # For other types, show a generic investigation page
        return render_template('investigate.html', alert=alert)

def create_security_alert(user_id, alert_type, severity, title, description, source=None, confidence=None, evidence=None):
    """
    Helper function to create a new security alert
    """
    try:
        alert = SecurityAlert(
            user_id=user_id,
            alert_type=alert_type,
            severity=severity,
            title=title,
            description=description,
            source=source,
            confidence=confidence,
            evidence=evidence,
            ip_address=request.remote_addr,
            user_agent=request.user_agent.string,
            status='new'
        )
        db.session.add(alert)
        db.session.commit()
        return alert
    except Exception as e:
        logger.error(f"Error creating security alert: {str(e)}")
        return None

# Modify the detect_phishing function to create alerts
import os
import json
import torch
import logging
from flask import Flask
from flask_login import current_user
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Define label classes exactly as used during training
label_classes = ['Legitimate', 'Phishing']  # Adjust if different during training

# Load fine-tuned DistilBERT model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "E:/DFD-ViT/Phishing_model"  # Path where your fine-tuned model is saved

# Load tokenizer and model
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.to(device)
model.eval()

# Optional: Flask app init
# app = Flask(__name__)

def detect_phishing(content, content_type):
    results = {
        'is_phishing': False,
        'risk_level': 'Low',
        'warnings': [],
        'details': {},
        'confidence': 0.0,
        'model_prediction': None
    }

    try:
        if content_type == 'email':
            inputs = tokenizer(content, return_tensors="pt", truncation=True, padding=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                pred_idx = torch.argmax(probs, dim=1).item()
                confidence = probs[0][pred_idx].item()

            predicted_label = label_classes[pred_idx]
            results['confidence'] = round(confidence * 100, 2)
            results['model_prediction'] = predicted_label
            results['is_phishing'] = predicted_label.lower() == 'phishing'

            if results['is_phishing']:
                results['risk_level'] = 'High' if confidence > 0.8 else 'Medium'
                results['warnings'].append(
                    f"Model classified as PHISHING with {results['confidence']}% confidence"
                )
            else:
                results['risk_level'] = 'Low'
                results['warnings'].append("Model classified as SAFE")

            if results['is_phishing'] and current_user.is_authenticated:
                severity = 'critical' if results['risk_level'] == 'High' else 'high'
                create_security_alert(
                    user_id=current_user.id,
                    alert_type='phishing',
                    severity=severity,
                    title=f"Phishing Attempt Detected - {content_type.upper()}",
                    description=f"Model detected phishing with risk '{results['risk_level']}' and confidence {results['confidence']}%",
                    source=content,
                    confidence=confidence,
                    evidence=json.dumps(results, indent=2)
                )

        elif content_type == 'url':
            # Sample dummy logic — replace with real URL model or rules
            phishing_keywords = ['verify', 'login', 'update', 'secure', 'account']
            score = sum(1 for word in phishing_keywords if word in content.lower())
            confidence = min(score / len(phishing_keywords), 1.0)

            if score > 2:
                results['is_phishing'] = True
                results['risk_level'] = 'Medium' if confidence < 0.8 else 'High'
                results['warnings'].append(f"Detected phishing-like pattern in URL")
                results['confidence'] = round(confidence * 100, 2)
                results['model_prediction'] = "phishing"
            else:
                results['warnings'].append("URL appears safe")
                results['model_prediction'] = "safe"
                results['confidence'] = round((1 - confidence) * 100, 2)

        return results

    except Exception as e:
        logging.error(f"Error in phishing detection: {str(e)}")
        return results

# Flask server entry (optional if you're integrating into a larger app)
if __name__ == '__main__':
    app.register_blueprint(detect_bp)  # Optional if using blueprint
    app.run(port=3000, debug=True)

