# Built a Mini LLM (Large Language Model) from Scratch using Python & PyTorch

> A hands-on Proof Of Concept (POC) project that demonstrates how the core components of a Large Language Model (LLM) like GPT are built — from tokenization to embeddings — entirely from scratch using Python and PyTorch.

---

## Overview
This project dives deep into understanding how transformer-based LLMs process text, one layer at a time.  
Rather than using a pre-built model, this notebook manually builds and explains every key stage:

- Text preprocessing and tokenization  
- Vocabulary creation and token mapping  
- Dataset and dataloader pipeline for training  
- Token & positional embeddings using `torch.nn.Embedding`  
- Combining embeddings into model-ready inputs  

The result is a miniature version of an LLM input pipeline, showing how GPT-like architectures learn context and position information in language.

---

## Features & Key Concepts

### Tokenization
- Built custom tokenizers (`SimpleTokenizerV1` & `SimpleTokenizerV2`) using regex.  
- Integrated `tiktoken` to demonstrate modern Byte Pair Encoding (BPE) used in GPT models.  

### Vocabulary & Encoding
- Created a vocabulary map assigning a unique integer ID to each token.
- Implemented `encode()` and `decode()` functions for reversible text–token conversion.

### Dataset & Dataloader
- Designed a **PyTorch Dataset (`GPTDatasetV1`)** to prepare text sequences using a **sliding context window** for next-token prediction.
- Wrapped it with a configurable **DataLoader** for batching and training simulations.

###  Token & Positional Embeddings
- Implemented `token_embedding_layer = nn.Embedding(vocab_size, emb_dim)`  
- Added **learnable positional embeddings** to encode sequence order:
  ```python
  pos_embedding_layer = nn.Embedding(context_length, emb_dim)
  pos_embedding = pos_embedding_layer(torch.arange(max_length))
  input_embeddings = token_embeddings + pos_embedding
