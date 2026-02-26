import os
import pickle
import pandas as pd


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict():
    # твоя логика
    pass


if __name__ == "__main__":
    predict()
