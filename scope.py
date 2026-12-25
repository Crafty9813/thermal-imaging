import cv2
import board
import busio
import adafruit_mlx90640
import numpy as np

# 1. Initialize I2C
i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
sensor = adafruit_mlx90640.MLX90640(i2c)

# 2. Set refresh rate
sensor.refresh_rate = adafruit_mlx90640.RefreshRate.REFRESH_16_HZ

buf = np.zeros((768,), dtype=np.float32)

# Display dimensions
WIDTH = 640
HEIGHT = 480

# Crosshair settings
CROSSHAIR_COLOR = (0, 255, 0)  # Green (BGR)
LINE_THICKNESS = 1
CROSSHAIR_SIZE = 35
CENTER_CIRCLE_RADIUS = 8

while True:
    try:
        sensor.getFrame(buf)
    except ValueError:
        continue

    # Create thermal image
    norm = cv2.normalize(
        buf.reshape(24, 32),
        None,
        0,
        255,
        cv2.NORM_MINMAX,
        cv2.CV_8U
    )

    heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)

    # Resize image
    resized = cv2.resize(
        heatmap,
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    # Calculate center
    center_x = WIDTH // 2
    center_y = HEIGHT // 2

    # Draw horizontal crosshair
    cv2.line(
        resized,
        (center_x - CROSSHAIR_SIZE, center_y),
        (center_x + CROSSHAIR_SIZE, center_y),
        CROSSHAIR_COLOR,
        LINE_THICKNESS
    )

    # Draw vertical crosshair
    cv2.line(
        resized,
        (center_x, center_y - CROSSHAIR_SIZE),
        (center_x, center_y + CROSSHAIR_SIZE),
        CROSSHAIR_COLOR,
        LINE_THICKNESS
    )

    # Draw center circle
    cv2.circle(
        resized,
        (center_x, center_y),
        CENTER_CIRCLE_RADIUS,
        CROSSHAIR_COLOR,
        LINE_THICKNESS
    )

    # Display
    cv2.imshow("Thermal Scope", resized)

    if cv2.waitKey(1) == ord('q'):
        break

cv2.destroyAllWindows()
