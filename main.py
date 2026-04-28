# main.py
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import Config
import train
import test
import sys


def main():
    print("===================================")
    print(f"🚀 Running Project - Dataset: {Config.DATASET}")
    print("===================================")

    mode = sys.argv[1] if len(sys.argv) > 1 else "train"

    if mode == "train":
        train.train()

    elif mode == "test":
        test.test()

    else:
        print("❌ Invalid mode! Choose 'train' or 'test'")


if __name__ == "__main__":
    main()