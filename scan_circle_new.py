import numpy as np
import cv2
import os

# --- Set input path ---
folder = "Radar Grabs 2025 02 24-02"
indir = os.path.join("C:\\Users", "au784040", "Documents_C", "NS1_Vert_Radar", "TestData", folder)

jpg_files = [f for f in os.listdir(indir) if f.lower().endswith(".jpg")]
files = sorted(jpg_files)
files = [files[i] for i in [4, 31, 50]]

for file in files: 
    print(f"Processing: {file}")

    image = cv2.imread(os.path.join(indir, file))
    if image is None:
        print("Error: Image not found.")
        exit()

    # --- Utility: Resize for display ---
    def show_resized(img, width=1000, title="Progress"):
        h, w = img.shape[:2]
        scale = width / w
        resized = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.imshow(title, resized)
        cv2.waitKey(0)

    cv2.namedWindow("Progress", cv2.WINDOW_NORMAL)

    # --- Convert to HSV ---
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    show_resized(image)

    # --- Blue mask ---
    lower_blue = np.array([110, 50, 50])
    upper_blue = np.array([130, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    show_resized(mask)

    # Define yellow mask
    lower_yellow = np.array([20, 40, 40])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Optional: exclude green from yellow to avoid false positives
    green_lower = np.array([35, 50, 50])
    green_upper = np.array([85, 255, 255])
    mask_green = cv2.inRange(hsv, green_lower, green_upper)
    mask_yellow = cv2.bitwise_and(mask_yellow, cv2.bitwise_not(mask_green))

    # Combine blue and yellow masks
    mask_combined = cv2.bitwise_or(mask, mask_yellow)
    show_resized(mask_combined)


    # --- Morphological clean-up ---
    kernel = np.ones((5, 5), np.uint8)
    mask_opened = cv2.morphologyEx(mask_combined, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_opened, cv2.MORPH_CLOSE, kernel)
    show_resized(mask_clean)

    # --- Contours ---
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("No contours found.")
        exit()

    contour_debug = image.copy()
    cv2.drawContours(contour_debug, contours, -1, (0, 0, 255), 1)
    show_resized(contour_debug)

    largest = max(contours, key=cv2.contourArea)

    largest_debug = image.copy()
    cv2.drawContours(largest_debug, [largest], -1, (255, 0, 0), 2)
    show_resized(largest_debug)

    # --- Approximate contour ---
    epsilon = 0.01 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    approx_debug = image.copy()
    cv2.drawContours(approx_debug, [approx], -1, (0, 255, 255), 2)
    show_resized(approx_debug)

    # --- Fit ellipse ---
    if len(approx) >= 5:
        ellipse = cv2.fitEllipse(approx)
        (xc, yc), (width, height), angle = ellipse
        print(f"✔ Ellipse center:                   ({xc:.2f}, {yc:.2f})")
        print(f"✔ Ellipse width:                     {width:.2f}")
        print(f"✔ Ellipse height:                    {height:.2f}")
        print(f"✔ Ellipse radius bounding circle:    {height/2:.2f}")
        print(f"✔ Ellipse angle:                     {angle:.2f} degrees")
        print(f"✔ Warp (width/height):               {width/height:.3f}")

        ellipse_debug = image.copy()
        cv2.ellipse(ellipse_debug, ellipse, (0, 255, 0), 2)
        show_resized(ellipse_debug)
    else:
        print("⚠ Not enough points to fit an ellipse.")

    cv2.destroyAllWindows()