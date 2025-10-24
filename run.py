from src.main import train, predict
import argparse

p = argparse.ArgumentParser()
p.add_argument("cmd", choices=["train", "predict"])
p.add_argument("--epochs", type=int, default=5)
args = p.parse_args()

if args.cmd == "train":
    train(epochs=args.epochs)
elif args.cmd == "predict":
    predict()



# python run.py predict  
# python run.py train --epochs 5