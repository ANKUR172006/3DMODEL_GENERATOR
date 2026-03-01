import cv2
import numpy as np

def generate_samples():
    # Create blank images (black background)
    front = np.zeros((512, 512, 3), dtype=np.uint8)
    side = np.zeros((512, 512, 3), dtype=np.uint8)
    back = np.zeros((512, 512, 3), dtype=np.uint8)

    # Front: A red circle with a blue stripe
    cv2.circle(front, (256, 256), 150, (0, 0, 255), -1)  # Red sphere
    cv2.rectangle(front, (200, 106), (312, 406), (255, 0, 0), -1) # Blue vertical stripe

    # Side: An ellipse (since it might be narrower from the side) with a green dot
    cv2.ellipse(side, (256, 256), (100, 150), 0, 0, 360, (0, 0, 255), -1)
    cv2.circle(side, (300, 256), 40, (0, 255, 0), -1)

    # Back: A red circle with a yellow square
    cv2.circle(back, (256, 256), 150, (0, 0, 255), -1)
    cv2.rectangle(back, (216, 216), (296, 296), (0, 255, 255), -1)

    # Add some noise/texture so depth estimation works better
    noise = np.random.randint(0, 50, (512, 512, 3), dtype=np.uint8)
    
    front = cv2.addWeighted(front, 0.8, noise, 0.2, 0)
    side = cv2.addWeighted(side, 0.8, noise, 0.2, 0)
    back = cv2.addWeighted(back, 0.8, noise, 0.2, 0)

    # Mask out the background noise
    front[np.where((front == [255, 255, 255]).all(axis=2))] = 0
    
    cv2.imwrite("sample_front.png", front)
    cv2.imwrite("sample_side.png", side)
    cv2.imwrite("sample_back.png", back)
    
    print("Generated sample_front.png, sample_side.png, sample_back.png")

if __name__ == "__main__":
    generate_samples()
