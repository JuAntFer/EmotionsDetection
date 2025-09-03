import os
import cv2
import numpy as np
from util import get_face_landmarks

def prepare_landmark_dataset(
    data_dir,
    output_file="data.txt",
    samples_per_emotion=100,
    expected_landmark_len=1404
):
    """
    Prepare a dataset of facial landmarks for emotion recognition.

    Parameters:
        data_dir (str): Root directory containing emotion subfolders.
        output_file (str): Path where the dataset will be saved.
        samples_per_emotion (int): Max number of samples per emotion.
        expected_landmark_len (int): Expected number of landmark features per face.

    Output:
        Saves dataset in text format:
        Each row = [landmark features..., emotion_label]
    """
    output = []

    # Loop through each emotion folder
    for emotion_idx, emotion in enumerate(sorted(os.listdir(data_dir))):
        emotion_path = os.path.join(data_dir, emotion)
        if not os.path.isdir(emotion_path):
            continue  # skip non-folder files

        print(f"Processing emotion: {emotion} (label={emotion_idx})")
        idx_per_emotion = 0

        # Loop through images in emotion folder
        for img_name in os.listdir(emotion_path):
            if idx_per_emotion >= samples_per_emotion:
                break

            image_path = os.path.join(emotion_path, img_name)
            image = cv2.imread(image_path)

            if image is None:
                print(f"⚠️ Skipping unreadable file: {image_path}")
                continue

            face_landmarks = get_face_landmarks(image, gray=False)

            # Only accept if landmarks are valid
            if face_landmarks and len(face_landmarks) == expected_landmark_len:
                idx_per_emotion += 1
                sample = face_landmarks + [emotion_idx]  # append label
                output.append(sample)
        
        print(f"✅ {emotion} done ({idx_per_emotion} samples).")

    # Save the dataset
    if output:
        np.savetxt(output_file, np.asarray(output), fmt="%.6f")
        print(f"\n🎯 Dataset saved to {output_file} with {len(output)} samples.")
    else:
        print("❌ No valid data collected.")


if __name__ == "__main__":
    data_dir = "C:/your/path/to/emotions_training_dataset"
    prepare_landmark_dataset(data_dir, output_file="data.txt")

