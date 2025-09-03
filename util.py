import cv2
import mediapipe as mp

def get_face_landmarks(image, draw=False, static_image_mode=True, gray=False):
    """
    Detect face landmarks using MediaPipe Face Mesh.

    Parameters:
        image (np.ndarray): Input image (BGR or grayscale).
        draw (bool): If True, draw landmarks on the image.
        static_image_mode (bool): Whether to treat the image as a still image.
        gray (bool): If True, assumes image is grayscale and converts to RGB.

    Returns:
        image_landmarks (list): Flattened list of normalized landmark coordinates [x1, y1, z1, ..., x468, y468, z468].
    """

    # Convert image to RGB if it's grayscale
    if gray:
        image_input_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image_input_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=static_image_mode,
        max_num_faces=1,
        min_detection_confidence=0.5
    )

    results = face_mesh.process(image_input_rgb)
    image_landmarks = []

    if results.multi_face_landmarks:

        if draw:
            mp_drawing = mp.solutions.drawing_utils
            drawing_spec = mp_drawing.DrawingSpec(thickness=2, circle_radius=1)
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=results.multi_face_landmarks[0],
                connections=mp.solutions.face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=drawing_spec,
                connection_drawing_spec=drawing_spec
            )

        landmarks = results.multi_face_landmarks[0].landmark
        xs_ = [pt.x for pt in landmarks]
        ys_ = [pt.y for pt in landmarks]
        zs_ = [pt.z for pt in landmarks]

        for j in range(len(xs_)):
            image_landmarks.append(xs_[j] - min(xs_))
            image_landmarks.append(ys_[j] - min(ys_))
            image_landmarks.append(zs_[j] - min(zs_))

    return image_landmarks
