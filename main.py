import math
import random
import time
from dataclasses import dataclass

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe Tasks Initialization
def init_detector():
    try:
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
        return vision.HandLandmarker.create_from_options(options)
    except Exception as e:
        print(f"ERROR: Could not initialize MediaPipe: {e}")
        return None

detector = init_detector()

@dataclass
class Particle:
    theta: float
    phi: float
    orbit_speed_theta: float
    orbit_speed_phi: float
    size: float
    base_radius: float
    connections: list = None

def generate_particles(count):
    particles = []
    for _ in range(count):
        theta = random.uniform(0, math.pi * 2.0)
        phi = math.acos(random.uniform(-1.0, 1.0))
        orbit_speed_theta = random.uniform(0.005, 0.015)
        orbit_speed_phi = random.uniform(0.002, 0.008)
        size = random.uniform(1.2, 2.2)
        particles.append(Particle(theta, phi, orbit_speed_theta, orbit_speed_phi, size, 1.0, []))
    
    for i in range(count):
        p1 = particles[i]
        dists = []
        for j in range(count):
            if i == j: continue
            p2 = particles[j]
            d = abs(p1.theta - p2.theta) + abs(p1.phi - p2.phi)
            dists.append((d, j))
        dists.sort()
        p1.connections = [idx for _, idx in dists[:2]]
    return particles

def project_particle(p, center, sphere_radius, time_offset, fov=800):
    x = p.base_radius * math.sin(p.phi) * math.cos(p.theta + time_offset * p.orbit_speed_theta)
    y = p.base_radius * math.cos(p.phi + time_offset * p.orbit_speed_phi)
    z = p.base_radius * math.sin(p.phi) * math.sin(p.theta + time_offset * p.orbit_speed_theta)
    
    slow_rot = time_offset * 0.25
    rx = x * math.cos(slow_rot) - z * math.sin(slow_rot)
    rz = x * math.sin(slow_rot) + z * math.cos(slow_rot)
    ry = y
    
    depth_scale = fov / (fov + (rz * sphere_radius) + sphere_radius)
    screen_x = int(center[0] + rx * sphere_radius * depth_scale)
    screen_y = int(center[1] + ry * sphere_radius * depth_scale)
    return screen_x, screen_y, depth_scale, rz

def render_hologram(frame, particles, center, sphere_radius, activation, t, trail_buffer, is_mini=False):
    if activation < 0.01: return
    h, w = frame.shape[:2]
    color_core = (255, 255, 250)
    color_glow = (255, 191, 0)
    
    hologram_layer = np.zeros_like(frame)
    projected = []
    
    # Scale parameters
    line_limit = 200 if is_mini else 350
    
    for p in particles:
        px, py, d_scale, depth = project_particle(p, center, sphere_radius, t, fov=1200 if is_mini else 800)
        projected.append((px, py, d_scale, depth, p.size))
    
    # Line Lattice
    line_alpha = np.interp(sphere_radius, [50 if is_mini else 150, line_limit], [0.8, 0.0])
    if line_alpha > 0.01:
        for i, p in enumerate(particles):
            x1, y1, d1, _, _ = projected[i]
            if not (0 <= x1 < w and 0 <= y1 < h): continue
            for conn_idx in p.connections:
                if conn_idx < i: continue
                x2, y2, d2, _, _ = projected[conn_idx]
                if not (0 <= x2 < w and 0 <= y2 < h): continue
                cv2.line(hologram_layer, (x1, y1), (x2, y2), color_glow, 1, cv2.LINE_AA)

    # Atoms
    projected_sorted = sorted(enumerate(projected), key=lambda x: x[1][3], reverse=True)
    for i, (px, py, d_scale, depth, base_size) in projected_sorted:
        if not (0 <= px < w and 0 <= py < h): continue
        size = max(1, int(base_size * d_scale * (1.2 if is_mini else 1.6)))
        cv2.circle(hologram_layer, (px, py), int(size * 4), color_glow, -1, cv2.LINE_AA)
        cv2.circle(hologram_layer, (px, py), size, color_core, -1, cv2.LINE_AA)

    # Trails and Bloom
    cv2.addWeighted(trail_buffer, 0.85 if is_mini else 0.88, hologram_layer, 0.15 * activation, 0, dst=trail_buffer)
    bloom = cv2.GaussianBlur(trail_buffer, (9, 9) if is_mini else (13, 13), 0)
    cv2.addWeighted(frame, 1.0, bloom, 0.6 * activation, 0, dst=frame)
    cv2.addWeighted(frame, 1.0, trail_buffer, 1.0 * activation, 0, dst=frame)

def main():
    w, h = 1280, 720
    cap = None
    
    print("DEBUG: Detecting camera...")
    # Try different backends and indices for maximum compatibility on Windows
    # 700 = CAP_MSMF, 1200 = CAP_DSHOW, None = Default
    for backend in [None, cv2.CAP_MSMF, cv2.CAP_DSHOW]:
        for idx in [0, 1, 2]:
            try:
                b_name = "DEFAULT" if backend is None else ("MSMF" if backend == cv2.CAP_MSMF else "DSHOW")
                # print(f"DEBUG: Trying camera {idx} with {b_name}...")
                test_cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
                
                if test_cap.isOpened():
                    # Force resolution which can sometimes "wake up" the driver
                    test_cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                    test_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                    ret, test_frame = test_cap.read()
                    if ret and test_frame is not None:
                        print(f"DEBUG: SUCCESS! Using Camera {idx} with {b_name} backend.")
                        cap = test_cap
                        break
                test_cap.release()
            except: continue
        if cap: break
    
    if cap is None:
        print("WARNING: Could not open any camera. Operating in MOCK MODE.")
    
    cv2.namedWindow("Stark Hologram - Iron Man 2", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Stark Hologram - Iron Man 2", w, h)

    particles = generate_particles(160)
    trail_buffer = np.zeros((h, w, 3), dtype=np.uint8)
    
    activation, sphere_radius = 0.0, 160
    mode = "IDLE"
    pinch_point = (w//2, h//2)
    last_time = time.time()

    while True:
        now = time.time()
        last_time = now

        frame = None
        if cap:
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                cap = None
            else:
                frame = cv2.flip(frame, 1)
                frame = cv2.resize(frame, (w, h))

        if frame is None:
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            for i in range(0, w, 80): cv2.line(frame, (i, 0), (i, h), (10, 5, 0), 1)
            for i in range(0, h, 80): cv2.line(frame, (0, i), (w, i), (10, 5, 0), 1)

        target_activation, target_radius = 0.0, 160
        target_mode = mode
        
        if detector:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            res = detector.detect(mp_image)

            if res.hand_landmarks:
                if len(res.hand_landmarks) == 2:
                    target_mode = "ATOMS"
                    h1, h2 = res.hand_landmarks[0][9], res.hand_landmarks[1][9]
                    dist = math.sqrt((h1.x - h2.x)**2 + (h1.y - h2.y)**2)
                    target_radius = int(np.interp(dist, [0.1, 0.7], [100, 550]))
                    target_activation = 1.0
                else:
                    l = res.hand_landmarks[0]
                    t_tip, i_tip = l[4], l[8]
                    pinch_dist = math.sqrt((t_tip.x-i_tip.x)**2 + (t_tip.y-i_tip.y)**2 + (t_tip.z-i_tip.z)**2)
                    if pinch_dist < 0.06:
                        target_mode = "ELEMENT"
                        target_radius = 45 
                        pinch_point = (int((t_tip.x + i_tip.x)/2 * w), int((t_tip.y + i_tip.y)/2 * h))
                        target_activation = 1.0
                    else:
                        target_activation, target_mode = 0.0, "IDLE"
            else:
                target_activation, target_mode = (1.0, "ATOMS") if cap is None else (0.0, "IDLE")

        mode = target_mode
        activation += (target_activation - activation) * 0.15
        sphere_radius += (target_radius - sphere_radius) * 0.15

        # Dim the background less so it's visible (0.4 instead of 0.12)
        frame_dimmed = (frame.astype(float) * 0.4).astype(np.uint8)
        
        center = pinch_point if mode == "ELEMENT" else (w//2, h//2)
        render_hologram(frame_dimmed, particles, center, sphere_radius, activation, now, trail_buffer, is_mini=(mode=="ELEMENT"))
        
        # HUD
        color = (255, 191, 0)
        cv2.putText(frame_dimmed, f"SYSTEM: {mode}", (50, h-40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        if cap:
            cv2.putText(frame_dimmed, "CAMERA: CONNECTED", (w-200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 100), 1, cv2.LINE_AA)

        cv2.imshow("Stark Hologram - Iron Man 2", frame_dimmed)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    if cap: cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
