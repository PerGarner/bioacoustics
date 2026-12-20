import wandb
import random

run = wandb.init(project="wandb-connection-test")

for step in range(50):
    loss = 1.0 / (step + 1) + random.random() * 0.1
    wandb.log({"step": step, "loss": loss})

run.finish()
