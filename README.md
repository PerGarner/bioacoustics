# bioacoustics
Bachelor thesis  - Detector and classifier for pilot whale vocalizations - very early phase

# UV package manager
Recommended. To install run:
curl -LsSf https://astral.sh/uv/install.sh | sh

# Weight and biases connection test
To login to WandB, run:
uv run wandb login
and paste your API key.
then execute:
uv run src/test_scripts/wandb_test.py

# WandB + GPU use test
similar and run
uv run src/test_scripts/gpu_test.py
