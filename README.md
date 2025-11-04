# Quantization in Depth

This repository contains code examples, notebooks and exercises that accompany Quantization in Depth.

---

## Learning Outcomes

By working through this repository you will learn how to:

- Implement and customise **linear quantization** (symmetric vs asymmetric) for model weights.
- Apply quantization at different granularities: per-tensor, per-channel, and per-group.
- Build a general-purpose quantiser in PyTorch to quantise dense layers of open-source models from 32-bit to 8-bit or even 2-bit.
- Explore weight-packing techniques (e.g., packing four 2-bit weights into one 8-bit integer).
- Measure and compare performance-space trade-offs in quantised models.

---

## Setup Instructions

1. **Clone the repository**

2. **Install required libraries**

   ```bash
   pip install torch transformers huggingface_hub
   ```

3. **Run notebooks or scripts**

   - Launch Jupyter and open files in the folder.
   - Execute the example scripts to apply quantisation workflows.

---

## How to Get Started

- Begin with the “Quantize and De-quantise a Tensor” example to understand the basics of mapping floats → ints → floats.
- Progress through lessons on scale & zero-point computation, symmetric vs asymmetric quantisation, and per-channel/group quantisation.
- Move to advanced examples: replacing standard PyTorch layers with quantised layers, applying quantisation to full models, and weight-packing.
- Use the final notebook to test quantised model performance, compression ratio, and inference behaviour.

---

## Why This Matters

Quantisation is a critical technique for compressing large AI models so that they can run efficiently on resource-constrained hardware, reduce memory footprint, and improve inference speed. This course and code repo provide you with hands-on tools and theory to go beyond library abstractions and build custom quantisation pipelines.

---
