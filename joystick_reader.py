import serial

PORT = "COM3"      # <- change this to your port
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=1)
print("Listening... move the joystick (Ctrl+C to stop)")

while True:
    line = ser.readline().decode(errors="ignore").strip()
    if line.startswith("J,"):
        _, x, y, btn = line.split(",")
        print(f"x={int(x):4d}  y={int(y):4d}  button={btn}")
