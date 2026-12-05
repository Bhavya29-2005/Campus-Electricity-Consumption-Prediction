
from prefect import flow, task
import subprocess
import sys

@task
def generate_dataset():
    subprocess.run(
        [sys.executable, "src/generate_data.py"],
        check=True
    )

@task
def create_features():
    subprocess.run(
        [sys.executable, "src/features.py"],
        check=True
    )

@task
def train_models():
    subprocess.run(
        [sys.executable, "src/train.py"],
        check=True
    )

@flow(name="Campus Electricity MLOps Pipeline")
def campus_electricity_pipeline():
    generate_dataset()
    create_features()
    train_models()

if __name__ == "__main__":
    campus_electricity_pipeline()
