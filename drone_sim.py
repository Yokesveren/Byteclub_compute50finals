import math
import serial
import pygame

PORT = "COM3"      # <- change this to your port
BAUD = 115200

# ---------- settings you can tweak ----------
WIDTH, HEIGHT = 900, 600
MAX_SPEED = 5      # pixels per frame at full push
# --------------------------------------------

ser = serial.Serial(PORT, BAUD, timeout=0)   # timeout=0: never wait
buffer = ""

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Drone Simulation")
font = pygame.font.SysFont("arial", 20)
clock = pygame.time.Clock()

# drone state
drone_x, drone_y = WIDTH // 2, HEIGHT // 2
angle = 0.0
trail = []
manual_mode = True
joy_x, joy_y, btn, last_btn = 0, 0, 0, 0

def read_joystick():
    """Read whatever the ESP32 has sent; keep only the latest values."""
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
                pass   # ignore a broken line

def draw_drone(x, y, ang):
    # a simple triangle that points where the drone is heading
    size = 16
    pts = []
    for a, r in [(0, size), (140, size), (220, size)]:
        rad = math.radians(ang + a)
        pts.append((x + r * math.sin(rad), y - r * math.cos(rad)))
    pygame.draw.polygon(screen, (0, 200, 255), pts)
    pygame.draw.circle(screen, (255, 255, 255), (int(x), int(y)), 4)

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    read_joystick()

    # button press (not hold) switches the mode
    if btn == 1 and last_btn == 0:
        manual_mode = not manual_mode
    last_btn = btn

    # move only in manual mode
    if manual_mode and (joy_x != 0 or joy_y != 0):
        dx = joy_x / 100 * MAX_SPEED
        dy = -joy_y / 100 * MAX_SPEED      # screen Y goes down, so flip
        drone_x = max(0, min(WIDTH, drone_x + dx))
        drone_y = max(0, min(HEIGHT, drone_y + dy))
        angle = math.degrees(math.atan2(dx, -dy))
        trail.append((drone_x, drone_y))
        trail = trail[-200:]               # keep the last 200 points

    # ---------- draw ----------
    screen.fill((25, 30, 40))
    for gx in range(0, WIDTH, 50):
        pygame.draw.line(screen, (40, 48, 60), (gx, 0), (gx, HEIGHT))
    for gy in range(0, HEIGHT, 50):
        pygame.draw.line(screen, (40, 48, 60), (0, gy), (WIDTH, gy))
    if len(trail) > 1:
        pygame.draw.lines(screen, (0, 120, 160), False, trail, 2)
    draw_drone(drone_x, drone_y, angle)

    mode_text = "MANUAL" if manual_mode else "AUTO"
    color = (80, 255, 120) if manual_mode else (255, 200, 60)
    screen.blit(font.render(f"Mode: {mode_text}   (press joystick button)", True, color), (15, 12))
    screen.blit(font.render(f"Joystick x={joy_x:4d}  y={joy_y:4d}", True, (200, 200, 200)), (15, 40))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
ser.close()
