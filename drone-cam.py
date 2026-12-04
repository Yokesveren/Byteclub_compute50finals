import math
import time
import serial
import pygame
import cv2
import numpy as np
from ultralytics import YOLO

PORT = "COM3"      # <- change this to your port
BAUD = 115200
CAMERA_INDEX = 0

# ---------- settings you can tweak ----------
MAP_W, MAP_H = 900, 600
PANEL_W = 420
WIDTH, HEIGHT = MAP_W + PANEL_W, MAP_H
MAX_SPEED = 5           # manual mode speed
AUTO_SPEED = 3          # auto mode speed (pixels per frame)
HOVER_TIME = 2.0        # seconds to stop and hover when a new person is found
MARGIN = 60             # distance of the search path from the map edges
ROW_SPACING = 100       # gap between search rows
CAM_W, CAM_H = 400, 280
ZOOM = 1.3
DETECT_EVERY = 5
CONFIDENCE = 0.4
PIN_MIN_DISTANCE = 60
PIN_COOLDOWN = 2.0
# --------------------------------------------

ser = serial.Serial(PORT, BAUD, timeout=0)
buffer = ""

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera_ok = cap.isOpened()

print("Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("Model ready.")

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Drone Simulation")
font = pygame.font.SysFont("arial", 20)
small = pygame.font.SysFont("arial", 16)
clock = pygame.time.Clock()

# ---------- build the lawn-mower search path ----------
def build_search_path():
    pts = []
    y = MARGIN
    left_to_right = True
    while y <= MAP_H - MARGIN + 1:
        if left_to_right:
            pts.append((MARGIN, y))
            pts.append((MAP_W - MARGIN, y))
        else:
            pts.append((MAP_W - MARGIN, y))
            pts.append((MARGIN, y))
        left_to_right = not left_to_right
        y += ROW_SPACING
    return pts

search_path = build_search_path()
wp_index = 0

# drone state
drone_x, drone_y = MAP_W // 2, MAP_H // 2
angle = 0.0
trail = []
manual_mode = True
joy_x, joy_y, btn, last_btn = 0, 0, 0, 0
hover_until = 0.0
scan_count = 0

# camera / detection state
rgb_surface = None
thermal_surface = None
boxes = []
frame_count = 0
pins = []
last_pin_time = 0

def read_joystick():
    global buffer, joy_x, joy_y, btn
    data = ser.read(ser.in_waiting or 1).decode(errors="ignore")
    buffer += data
    while "\n" in buffer:
        line, buffer = buffer.split("\n", 1)
        line = line.strip()
        if line.startswith("J,"):
            try:
                _, x, y, b = line.split(",")
                joy_x, joy_y, btn = int(x), int(y), int(b)
            except ValueError:
                pass

def make_thermal(view_bgr, person_boxes):
    gray = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    heat = gray.astype(np.float32) * 0.55
    mask = np.zeros(gray.shape, dtype=np.float32)
    for (x1, y1, x2, y2, _) in person_boxes:
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (31, 31), 0)
    heat = np.clip(heat + mask * 200, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)

def draw_boxes(img_bgr, person_boxes, color):
    for (x1, y1, x2, y2, conf) in person_boxes:
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_bgr, f"PERSON {conf:.0%}", (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

def to_surface(img_bgr):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), (CAM_W, CAM_H), "RGB")

def process_camera(dx_pos, dy_pos):
    global rgb_surface, thermal_surface, boxes, frame_count
    if not camera_ok:
        return
    ok, frame = cap.read()
    if not ok:
        return

    fh, fw = frame.shape[:2]
    crop_w, crop_h = int(fw / ZOOM), int(fh / ZOOM)
    x0 = int(dx_pos / MAP_W * (fw - crop_w))
    y0 = int(dy_pos / MAP_H * (fh - crop_h))
    view = frame[y0:y0 + crop_h, x0:x0 + crop_w]
    view = cv2.resize(view, (CAM_W, CAM_H))

    frame_count += 1
    if frame_count % DETECT_EVERY == 0:
        result = model(view, classes=[0], conf=CONFIDENCE, imgsz=480, verbose=False)[0]
        boxes = []
        for b in result.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            boxes.append((x1, y1, x2, y2, float(b.conf[0])))

    rgb_img = view.copy()
    draw_boxes(rgb_img, boxes, (0, 255, 0))
    rgb_surface = to_surface(rgb_img)

    thermal_img = make_thermal(view, boxes)
    draw_boxes(thermal_img, boxes, (255, 255, 255))
    thermal_surface = to_surface(thermal_img)

def maybe_drop_pin():
    """Drop a survivor pin if a new person is seen. Returns True if a new pin was dropped."""
    global last_pin_time
    if not boxes:
        return False
    now = time.time()
    if now - last_pin_time < PIN_COOLDOWN:
        return False
    for (px, py) in pins:
        if math.hypot(px - drone_x, py - drone_y) < PIN_MIN_DISTANCE:
            return False
    pins.append((drone_x, drone_y))
    last_pin_time = now
    return True

def draw_drone(x, y, ang):
    size = 16
    pts = []
    for a, r in [(0, size), (140, size), (220, size)]:
        rad = math.radians(ang + a)
        pts.append((x + r * math.sin(rad), y - r * math.cos(rad)))
    pygame.draw.polygon(screen, (0, 200, 255), pts)
    pygame.draw.circle(screen, (255, 255, 255), (int(x), int(y)), 4)

def draw_box(x, y, title, surface, empty_text):
    pygame.draw.rect(screen, (15, 18, 25), (x, y, CAM_W, CAM_H))
    if surface is not None:
        screen.blit(surface, (x, y))
    else:
        t = small.render(empty_text, True, (130, 130, 130))
        screen.blit(t, (x + CAM_W // 2 - t.get_width() // 2, y + CAM_H // 2 - 8))
    pygame.draw.rect(screen, (70, 80, 100), (x, y, CAM_W, CAM_H), 2)
    screen.blit(small.render(title, True, (220, 220, 220)), (x + 6, y - 20))

def nearest_waypoint():
    best, best_d = 0, 1e9
    for i, (wx, wy) in enumerate(search_path):
        d = math.hypot(wx - drone_x, wy - drone_y)
        if d < best_d:
            best, best_d = i, d
    return best

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_c:
            pins.clear()

    read_joystick()

    # joystick button switches mode
    if btn == 1 and last_btn == 0:
        manual_mode = not manual_mode
        if not manual_mode:
            wp_index = nearest_waypoint()   # start auto from the closest point on the path
            hover_until = 0.0
    last_btn = btn

    status = ""
    now = time.time()

    if manual_mode:
        status = "Manual control"
        if joy_x != 0 or joy_y != 0:
            dx = joy_x / 100 * MAX_SPEED
            dy = -joy_y / 100 * MAX_SPEED
            drone_x = max(0, min(MAP_W, drone_x + dx))
            drone_y = max(0, min(MAP_H, drone_y + dy))
            angle = math.degrees(math.atan2(dx, -dy))
            trail.append((drone_x, drone_y))
            trail = trail[-200:]
    else:
        if now < hover_until:
            status = "PERSON FOUND - hovering"
        else:
            status = f"Searching... (sweep {scan_count + 1})"
            tx, ty = search_path[wp_index]
            dist = math.hypot(tx - drone_x, ty - drone_y)
            if dist <= AUTO_SPEED:
                drone_x, drone_y = tx, ty
                wp_index += 1
                if wp_index >= len(search_path):
                    wp_index = 0
                    scan_count += 1
            else:
                dx = (tx - drone_x) / dist * AUTO_SPEED
                dy = (ty - drone_y) / dist * AUTO_SPEED
                drone_x += dx
                drone_y += dy
                angle = math.degrees(math.atan2(dx, -dy))
                trail.append((drone_x, drone_y))
                trail = trail[-200:]

    process_camera(drone_x, drone_y)

    if maybe_drop_pin() and not manual_mode:
        hover_until = time.time() + HOVER_TIME

    # ---------- draw the map (left) ----------
    screen.fill((25, 30, 40))
    pygame.draw.rect(screen, (30, 36, 48), (0, 0, MAP_W, MAP_H))
    for gx in range(0, MAP_W, 50):
        pygame.draw.line(screen, (40, 48, 60), (gx, 0), (gx, MAP_H))
    for gy in range(0, MAP_H, 50):
        pygame.draw.line(screen, (40, 48, 60), (0, gy), (MAP_W, gy))

    # planned search path (faint dotted look)
    if not manual_mode:
        pygame.draw.lines(screen, (60, 75, 95), False, search_path, 1)

    if len(trail) > 1:
        pygame.draw.lines(screen, (0, 120, 160), False, trail, 2)

    for i, (px, py) in enumerate(pins, start=1):
        pygame.draw.circle(screen, (255, 60, 60), (int(px), int(py)), 10)
        pygame.draw.circle(screen, (255, 255, 255), (int(px), int(py)), 10, 2)
        screen.blit(small.render(f"S{i}", True, (255, 255, 255)), (px + 14, py - 8))

    fp_w, fp_h = 120, 84
    pygame.draw.rect(screen, (0, 160, 255),
                     (drone_x - fp_w // 2, drone_y - fp_h // 2, fp_w, fp_h), 1)
    draw_drone(drone_x, drone_y, angle)

    mode_text = "MANUAL" if manual_mode else "AUTO"
    color = (80, 255, 120) if manual_mode else (255, 200, 60)
    screen.blit(font.render(f"Mode: {mode_text}   (press joystick button)", True, color), (15, 12))
    screen.blit(font.render(f"Status: {status}", True, (230, 230, 230)), (15, 40))
    screen.blit(font.render(f"Survivors marked: {len(pins)}   (press C to clear)", True, (255, 120, 120)), (15, 68))

    # ---------- camera panel (right) ----------
    px0 = MAP_W + 10
    msg = "CAMERA NOT FOUND" if not camera_ok else "waiting for camera..."
    draw_box(px0, 40, f"DRONE CAMERA (RGB)  |  people in view: {len(boxes)}", rgb_surface, msg)
    draw_box(px0, 340, "THERMAL VIEW (simulated)", thermal_surface, msg)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
cap.release()
ser.close()
