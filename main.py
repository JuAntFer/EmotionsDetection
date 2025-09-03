import argparse
from landmark import prepare_landmark_dataset
from train import train_model
from test import test_emotion_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Emotion recognition pipeline controller")
    parser.add_argument(
        "--step",
        type=str,
        choices=["prepare", "train", "test"],
        required=True,
        help="Which step to run: prepare | train | test",
    )
    parser.add_argument("--data", type=str, default="C:/Users/judes/Desktop/data_opencv/emotions/light_train",
                        help="Dataset folder (for prepare)")
    parser.add_argument("--file", type=str, default="data.txt", help="Path to data file (for train)")
    parser.add_argument("--model", type=str, default="model.pkl", help="Path to save/load model")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (for test)")
    args = parser.parse_args()

    if args.step == "prepare":
        prepare_landmark_dataset(data_dir=args.data, output_file=args.file)
    elif args.step == "train":
        train_model(data_file=args.file, model_file=args.model)
    elif args.step == "test":
        test_emotion_model(model_file=args.model, camera_index=args.camera)
