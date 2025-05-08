import torch
import cv2
import numpy as np
from torchvision import transforms
from depth_anything_v2.dpt import DepthAnythingV2
from PIL import Image
import time
from ultralytics import YOLO

# === SETUP ===

device = "cuda" if torch.cuda.is_available() else "cpu"
# Load a pre-trained YOLOv11 pose model
pose_model = YOLO('yolo11n-pose.pt')  # Replace with the desired model variant
yolo_model = YOLO('yolo11n.pt')

checkpoint_path = "checkpoints/depth_anything_v2_vits.pth"
depth_model = DepthAnythingV2(encoder='vits', features=64, out_channels=[48, 96, 192, 384])
checkpoint = torch.load(checkpoint_path, map_location=device)
depth_model.load_state_dict(checkpoint)
depth_model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

lower_color = np.array([90, 140, 240])
upper_color = np.array([100, 170, 255])

# Tracking setup
track_id = 0
tracked_centers = {}

# === MAIN LOOP ===

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    start_time = time.time()
    yolo_results = yolo_model(frame)
    annotated_frame = yolo_results[0].plot()
    pose_results = pose_model(frame)
    pose_annotated_frame = pose_results[0].plot()

    height, width, _ = annotated_frame.shape
    q1 = int(width*0.15)  # 15% line
    q1m = int(width*0.25)  # 25% line
    q2 = int(width*0.85)  # 85% line
    q2m = int(width*0.75)  # 75% line
    qm = width // 2 # 50% line

    # Vertical reference lines
    cv2.line(annotated_frame, (q1, 0), (q1, height), (0, 255, 0), 1)
    cv2.line(annotated_frame, (q1m, 0), (q1m, height), (0, 255, 0), 1)
    cv2.line(annotated_frame, (qm, 0), (qm, height), (0, 255, 0), 2)
    cv2.line(annotated_frame, (q2m, 0), (q2m, height), (0, 255, 0), 1)
    cv2.line(annotated_frame, (q2, 0), (q2, height), (0, 255, 0), 1)

    # Human detection and tracking
    new_tracked_centers = {}
    for box in yolo_results[0].boxes:
        cls_id = int(box.cls[0])
        if cls_id == 0:  # Person
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            matched_id = None
            min_dist = float('inf')
            for tid, (prev_x, prev_y) in tracked_centers.items():
                dist = np.hypot(center_x - prev_x, center_y - prev_y)
                if dist < 50:
                    matched_id = tid
                    min_dist = dist

            if matched_id is not None:
                new_tracked_centers[matched_id] = (center_x, center_y)
                label = matched_id
            else:
                track_id += 1
                new_tracked_centers[track_id] = (center_x, center_y)
                label = track_id

            # Change the center dot color
            if q1m < center_x < q2m:  # Center between 20% and 80% lines
                dot_color = (0, 0, 255)  # Red
            if q1 < center_x < q1m:
                dot_color = (0, 255, 255) # Yellow
            if q2m < center_x < q2:
                dot_color = (0, 255, 255) # Yellow
            if center_x < q1 or center_x > q2:
                dot_color = (0, 255, 0)  # Green

            # Draw the center dot with the updated color
            cv2.circle(annotated_frame, (center_x, center_y), 5, dot_color, -1)
            cv2.putText(annotated_frame, f"ID {label}", (center_x + 10, center_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    tracked_centers = new_tracked_centers

    # Depth prediction
    resized_frame = cv2.resize(frame, (518, 518))
    rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = depth_model(input_tensor)

    depth = prediction.squeeze().cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    depth_vis = (depth * 255).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
    depth_colored = cv2.resize(depth_colored, (frame.shape[1], frame.shape[0]))

    color_mask = cv2.inRange(resized_frame, lower_color, upper_color)
    target_depth_values = depth[color_mask > 0]

    if len(target_depth_values) > 0:
        avg_depth = target_depth_values.mean()
        print(f"Average depth at target color: {avg_depth:.2f}")
    else:
        print("No target color pixels found.")

    fps = 1 / (time.time() - start_time)
    cv2.putText(depth_colored, f'FPS: {fps:.2f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow('YOLOv8 Detection', annotated_frame)
    cv2.imshow('Depth Map', depth_colored)
    cv2.imshow('Pose Estimation', pose_annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
