# GPT2 From Scratch

This repository contains a notebook-based implementation of a GPT-style language model built from first principles. The main project file is [LLM_Scratch1.ipynb](./LLM_Scratch1.ipynb), which progresses from tokenization and dataset preparation to embeddings, self-attention, transformer blocks, text generation, and checkpoint management.

## Project Contents

- `LLM_Scratch1.ipynb`: the main notebook containing the full implementation and experiments
- `README.md`: project overview and setup instructions

## What The Notebook Covers

The notebook appears to follow a build-up like this:

1. Creating tokens from raw text
2. Building simple custom tokenizers
3. Using `tiktoken` with GPT-2 encoding
4. Creating training samples with a custom PyTorch `Dataset` and `DataLoader`
5. Understanding token embeddings and positional embeddings
6. Implementing attention from first principles
7. Building self-attention modules in PyTorch
8. Building multi-head attention and transformer-style blocks
9. Defining a GPT-style model
10. Generating text with greedy decoding, temperature sampling, and top-k filtering
11. Saving and reloading model checkpoints

## Concepts Demonstrated

This repository focuses on the core mechanics behind transformer language models through direct implementation in PyTorch.

Topics demonstrated in the notebook include:

- Regex-based token splitting
- Vocabulary creation and token-id mapping
- GPT-2 BPE tokenization with `tiktoken`
- Sliding-window next-token prediction data preparation
- Learned token embeddings
- Learned positional embeddings
- Dot-product attention
- Scaled self-attention
- Multi-head attention
- Layer normalization
- Dropout
- Feed-forward layers
- Transformer blocks
- GPT-style autoregressive generation
- Model and optimizer checkpointing

## Model Notes

The notebook references GPT-2 style settings and includes a `GPT_CONFIG_124M` configuration with standard transformer components such as:

- vocabulary size
- context length
- embedding dimension
- number of attention heads
- number of layers
- dropout
- bias configuration

This means the notebook is not just a toy attention demo. It moves toward a recognizable GPT-style architecture that mirrors the structure of GPT-2 at a conceptual level.

## Requirements

You will need a Python environment with the following libraries available:

- `torch`
- `tiktoken`
- `re` (standard library)

Depending on how you run the notebook, you may also want:

- `jupyter`
- `notebook` or `jupyterlab`

Example installation:

```bash
pip install torch tiktoken jupyter
```

## Running The Notebook

1. Open the project folder.
2. Launch Jupyter Notebook or JupyterLab.
3. Open `LLM_Scratch1.ipynb`.
4. Run the cells from top to bottom.

Example:

```bash
jupyter notebook
```

or

```bash
jupyter lab
```

## Input Data

The notebook reads from a text file named `the-verdict.txt` in early cells. Make sure that file exists in the same directory as the notebook if you want to run those cells without modification.

If `the-verdict.txt` is missing, you can either:

- place the expected text file beside the notebook
- update the file path in the notebook
- replace it with another plain text corpus

## Output And Checkpoints

Later sections of the notebook save model data using files such as:

- `model.pth`
- `model_and_optimizer.pth`

These checkpoints are useful if you want to pause and resume experiments without rebuilding everything each time.

## Highlights

This notebook demonstrates the full modeling pipeline directly rather than relying only on high-level abstractions:

- how text becomes token IDs
- how token IDs become embeddings
- how attention scores are formed and normalized
- how context vectors are built
- how transformer blocks are stacked
- how next-token generation works in practice

It provides an end-to-end reference for building and inspecting a GPT-style architecture at the implementation level.

## Suggested Improvements

If you want to grow this repository beyond a single notebook, good next steps would be:

- split reusable model code into Python modules
- add a `requirements.txt`
- add a small sample dataset file to the repo
- add training-loss plots and evaluation notes
- add a section comparing your implementation with the original GPT-2 design
- add instructions for running on CPU vs GPU

## Repository Status

This repository currently centers around a single notebook implementation. As the project evolves, stable components can be refactored into reusable scripts and modules.

## Author

Created by `vardhan0812`.
