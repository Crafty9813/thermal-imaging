import cv2, board, busio, adafruit_mlx90640, numpy as np

# 1. Match the I2C frequency to your config.txt setting (800kHz or 1MHz)
i2c = busio.I2C(board.SCL, board.SDA, frequency=800000)
sensor = adafruit_mlx90640.MLX90640(i2c)

# 2. Bump refresh rate (REFRESH_8_HZ gives ~4 FPS, REFRESH_16_HZ gives ~8 FPS)
sensor.refresh_rate = adafruit_mlx90640.RefreshRate.REFRESH_16_HZ

buf = np.zeros((768,), dtype=np.float32)

while True:
    try:
        sensor.getFrame(buf)
    except ValueError:
        # Skip occasional dropped frames at high speeds
        continue

    norm = cv2.normalize(buf.reshape(24, 32), None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    
    # 3. INTER_LINEAR is faster than INTER_CUBIC while staying smooth
    resized = cv2.resize(heatmap, (640, 480), interpolation=cv2.INTER_LINEAR)
    cv2.imshow("Heat", resized)
    
    if cv2.waitKey(1) == ord('q'):
        break

cv2.destroyAllWindows()
