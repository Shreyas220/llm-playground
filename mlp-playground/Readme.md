# MLP Playground

**MLPs as Feature Detectors in Transformers**

---

## The Big Picture

In a transformer, two things happen to each token:

```
Token → [Attention] → [MLP] → Output
         "gather"     "detect"
```

**Attention** asks: "Which other words should I pay attention to?"
**MLP** asks: "Now that I have context, what *features* are present?"

This playground makes the MLP's job **visible** by using interpretable "neurons."

---

## The Intuition: MLPs as Expert Judges

Imagine a panel of expert judges at a talent show. Each judge specializes in detecting ONE thing:

```
🐾 Judge 1 (Animal Expert):  "Is this about animals?"
🏃 Judge 2 (Action Expert):  "Is this an action/verb?"
😊 Judge 3 (Emotion Expert): "Is this emotional?"
🏠 Judge 4 (Place Expert):   "Is this a location?"
📦 Judge 5 (Object Expert):  "Is this a physical thing?"
💭 Judge 6 (Abstract Expert): "Is this an abstract concept?"
```

When a word comes in, each judge gives a score:
- **High score** = "I recognize this pattern!" → neuron **fires**
- **Low score** = "Not my department"

---

## See It In Action

### Demo 1: Feature Detection

```bash
cargo run -- feature-demo cat
```

```
Word: "cat"

Feature Neuron Activations:
  Animal      4.03  ████████████████████  ← FIRES!
  Action      2.39  ███████████
  Object      2.26  ███████████
  Emotion     2.02  ██████████
  Abstract    1.50  ███████
  Place       1.46  ███████

Interpretation: "cat" strongly activates the Animal feature detector
```

The "Animal neuron" fires because "cat" is semantically close to animal concepts!

### Demo 2: Different Words, Different Neurons

```bash
cargo run -- feature-demo happy
```

```
Word: "happy"

Feature Neuron Activations:
  Emotion     4.06  ████████████████████  ← FIRES!
  Action      3.79  ██████████████████
  Abstract    3.34  ████████████████
  ...
```

Now the "Emotion neuron" fires instead!

```bash
cargo run -- feature-demo paris
```

```
Word: "paris"

Feature Neuron Activations:
  Place       3.05  ████████████████████  ← FIRES!
  Object      2.67  █████████████████
  ...
```

The "Place neuron" fires for cities!

### Demo 3: Feature Composition (Key Insight!)

What happens with multiple words?

```bash
cargo run -- feature-demo "happy cat"
```

```
Phrase: "happy cat"

"happy" features:
  Emotion     4.06  ███████████████
  Action      3.79  ███████████████

"cat" features:
  Animal      4.03  ███████████████
  Action      2.39  ███████████████

────────────────────────────────────────

Combined (averaged) features:
  Animal      3.27  ████████████████████  ← FIRES!
  Action      3.09  ██████████████████
  Emotion     3.04  ██████████████████    ← FIRES!

Interpretation: The phrase blends Animal and Emotion features
```

**This is exactly what MLPs do in transformers!** They detect which features are present in the (potentially mixed) representation.

---

## How Does This Work?

### Step 1: Building "Neurons" from Seed Words

We define semantic categories with example words:

| Neuron | Seed Words |
|--------|-----------|
| Animal | cat, dog, bird, fish, lion, tiger, bear, horse... |
| Action | run, jump, walk, eat, sleep, talk, play, read... |
| Emotion | happy, sad, angry, excited, scared, calm, love... |
| Place | city, country, house, building, school, park... |
| Object | book, table, chair, car, phone, computer, door... |
| Abstract | time, truth, idea, thought, freedom, knowledge... |

### Step 2: Compute the "Centroid" (Average Direction)

For each category, we average the GloVe embeddings of its seed words:

```
Animal_centroid = average(embed("cat"), embed("dog"), embed("bird"), ...)
```

This centroid points in the "animal direction" in embedding space.

### Step 3: Detection via Dot Product

To check if a word matches a category:

```
activation = dot_product(word_embedding, category_centroid)
```

- **High dot product** → vectors point same direction → MATCH!
- **Low dot product** → vectors point different directions → no match

### Step 4: ReLU Filters Out Negatives

```
output = ReLU(activation) = max(0, activation)
```

Only keep positive matches. Ignore "anti-matches."

---

## Why Non-Linearity Matters

### Demo: Linear vs ReLU vs GELU

```bash
cargo run -- nonlinearity-demo cat
```

```
┌────────────┬──────────┬──────────┬──────────┐
│ Feature    │   Linear │     ReLU │     GELU │
├────────────┼──────────┼──────────┼──────────┤
│ Animal     │     4.03 │     4.03 │     4.03 │
│ Action     │     2.39 │     2.39 │     2.37 │
│ Emotion    │     2.02 │     2.02 │     1.97 │
│ Place      │     1.46 │     1.46 │     1.36 │
│ Object     │     2.26 │     2.26 │     2.23 │
│ Abstract   │     1.50 │     1.50 │     1.40 │
└────────────┴──────────┴──────────┴──────────┘
```

> **Note:** In this example, "cat" happens to have all positive activations with
> our centroids, so ReLU/GELU don't block anything. In real trained MLPs with
> learned weights (not centroid-based), you'd see both positive and negative
> pre-activations. If a value were negative (e.g., -0.5), ReLU would output 0.00
> while Linear would pass -0.5 through—that's where the blocking matters.

**What blocking would look like:**
```
┌────────────┬──────────┬──────────┐
│ Feature    │   Linear │     ReLU │
├────────────┼──────────┼──────────┤
│ Positive   │     0.85 │     0.85 │  ← passes through
│ Negative   │    -0.42*│     0.00 │  ← BLOCKED by ReLU
└────────────┴──────────┴──────────┘
```

### The Problem: Linear Collapse

Without activation, stacked linear layers collapse:

```
y = W2 · (W1 · x) = (W2 · W1) · x = W_single · x
```

Two layers become one! No matter how many you stack.

### The Solution: Non-Linear Activation

With ReLU between layers:

```
y = W2 · ReLU(W1 · x)
```

Now the network can compute complex functions—different inputs activate different neurons, enabling **feature detection**.

### ReLU vs GELU

| Property | ReLU | GELU |
|----------|------|------|
| Formula | `max(0, x)` | `x · Φ(x)` |
| Negative inputs | Hard zero | Smooth suppression |
| Used in | Older models | GPT, BERT, modern |

```
ReLU:                    GELU:
     |                        |
   1 |      /               1 |      /
     |     /                  |    _/
   0 |----/                 0 |_-~/
     |                        |
     +----------              +----------
       -2  0  2                 -2  0  2
```

---

## Attention + MLP: The Complete Picture

### Demo: The Pipeline

> **Note:** This demo is a simplified illustration, not a real transformer block.
> It uses raw GloVe embeddings as Q/K/V without learned projections (Wq, Wk, Wv),
> multi-head attention, or positional encodings. The goal is to show *how*
> attention and MLP interact, not to replicate exact transformer mechanics.

```bash
cargo run -- pipeline "The happy cat sat quietly"
```

```
Sentence: "The happy cat sat quietly"

=== Transformer Layer: Attention → MLP ===

Focus word: "quietly"

BEFORE Attention (word in isolation):
  Action      2.64  ███████████████
  Emotion     2.55  ███████████████
  Abstract    2.42  ███████████████

Running Attention ("quietly" attends to context)...

  Attention weights:
    the           0.16  ███
    happy         0.20  ████
    cat           0.07  █
    sat           0.21  ████
    quietly       0.36  ███████

AFTER Attention (with context):
  Action      2.99  ███████████████
  Object      2.76  ███████████████
  Emotion     2.67  ███████████████

─────────────────────────────────────────────

Feature Changes (After - Before):
  Animal      0.99 →  1.84  (+0.86) ↑
  Object      2.24 →  2.76  (+0.53) ↑

Key insight: Context increased Animal feature by 0.86!
```

### What Just Happened?

1. **Before attention:** "quietly" has its own features (mostly Action/Emotion)
2. **Attention:** "quietly" looks at other words, sees "cat"
3. **After attention:** The representation now includes Animal features from "cat"!

**This is how transformers work:**
- Attention **mixes** information between tokens
- MLP **detects features** in the mixed representation

---

## The Math: MLP Forward Pass

### The Complete Formula

```
MLP(x) = W2 · activation(W1 · x + b1) + b2
```

Or written out:
```
Step 1:  h_pre = W1 · x + b1        (linear transformation, expand)
Step 2:  h = activation(h_pre)      (non-linearity)
Step 3:  y = W2 · h + b2            (linear transformation, project back)
```

---

### Step 1: Linear Transformation (Expand)

The first layer expands the representation to a higher dimension:

```
h_pre = W1 · x + b1
```

**Dimensions:**
- `x` = input vector (e.g., 50 dimensions for GloVe)
- `W1` = weight matrix (200 × 50) — each row is a "detector"
- `b1` = bias vector (200 dimensions)
- `h_pre` = hidden pre-activation (200 dimensions)

**Concrete Example (3→4 dims for simplicity):**

```
x = [0.5, -0.3, 0.8]       ← input (3 dims)

W1 = [[0.2,  0.1, -0.3],   ← neuron 0 weights
      [0.5, -0.2,  0.1],   ← neuron 1 weights
      [-0.1, 0.4,  0.2],   ← neuron 2 weights
      [0.3,  0.1,  0.5]]   ← neuron 3 weights

b1 = [0.1, 0.0, -0.1, 0.2] ← biases
```

**The computation (dot product for each neuron):**

```
neuron 0: (0.2×0.5) + (0.1×-0.3) + (-0.3×0.8) + 0.1
        = 0.10 + (-0.03) + (-0.24) + 0.1
        = -0.07

neuron 1: (0.5×0.5) + (-0.2×-0.3) + (0.1×0.8) + 0.0
        = 0.25 + 0.06 + 0.08 + 0.0
        = 0.39

neuron 2: (-0.1×0.5) + (0.4×-0.3) + (0.2×0.8) + (-0.1)
        = -0.05 + (-0.12) + 0.16 + (-0.1)
        = -0.11

neuron 3: (0.3×0.5) + (0.1×-0.3) + (0.5×0.8) + 0.2
        = 0.15 + (-0.03) + 0.40 + 0.2
        = 0.72
```

**Result:**
```
h_pre = [-0.07, 0.39, -0.11, 0.72]
```

---

### Step 2: Non-Linear Activation

This is where the magic happens. Apply activation function:

```
h = activation(h_pre)
```

**ReLU (Rectified Linear Unit):**
```
ReLU(x) = max(0, x)
```

Applying to our example:
```
h_pre = [-0.07, 0.39, -0.11, 0.72]

h     = [max(0,-0.07), max(0,0.39), max(0,-0.11), max(0,0.72)]
      = [0.00, 0.39, 0.00, 0.72]
         ↑           ↑
      killed!     killed!
```

**What just happened:**
- Neuron 0: -0.07 → 0.00 (negative = no match, blocked)
- Neuron 1: 0.39 → 0.39 (positive = match, passes through)
- Neuron 2: -0.11 → 0.00 (negative = no match, blocked)
- Neuron 3: 0.72 → 0.72 (positive = strong match, passes through)

**GELU (used in modern transformers):**
```
GELU(x) = x · Φ(x)   where Φ is the standard normal CDF

Approximation: GELU(x) ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))
```

Applying GELU:
```
h_pre = [-0.07, 0.39, -0.11, 0.72]
h     = [-0.03, 0.30, -0.05, 0.58]
          ↑            ↑
    small negative   small negative
    (not fully killed)
```

GELU is "softer" — small negatives aren't completely zeroed.

---

### Step 3: Linear Transformation (Project)

The second layer projects back to the original dimension:

```
y = W2 · h + b2
```

**Dimensions:**
- `h` = hidden post-activation (200 dimensions)
- `W2` = weight matrix (50 × 200)
- `b2` = bias vector (50 dimensions)
- `y` = output (50 dimensions, same as input)

**Continuing our example (4→3 dims):**

```
h = [0.00, 0.39, 0.00, 0.72]    ← from ReLU

W2 = [[0.1, 0.3, -0.2, 0.4],   ← output dim 0
      [0.2, -0.1, 0.3, 0.1],   ← output dim 1
      [-0.3, 0.2, 0.1, 0.5]]   ← output dim 2

b2 = [0.0, 0.1, -0.1]
```

**The computation:**
```
output 0: (0.1×0) + (0.3×0.39) + (-0.2×0) + (0.4×0.72) + 0.0
        = 0 + 0.117 + 0 + 0.288 + 0
        = 0.405

output 1: (0.2×0) + (-0.1×0.39) + (0.3×0) + (0.1×0.72) + 0.1
        = 0 + (-0.039) + 0 + 0.072 + 0.1
        = 0.133

output 2: (-0.3×0) + (0.2×0.39) + (0.1×0) + (0.5×0.72) + (-0.1)
        = 0 + 0.078 + 0 + 0.36 + (-0.1)
        = 0.338
```

**Final output:**
```
y = [0.405, 0.133, 0.338]
```

---

### Complete Flow Summary

```
Input:     x = [0.5, -0.3, 0.8]           (3 dims)
              ↓
W1·x + b1: h_pre = [-0.07, 0.39, -0.11, 0.72]  (4 dims, expanded)
              ↓
ReLU:      h = [0.00, 0.39, 0.00, 0.72]   (negatives killed)
              ↓
W2·h + b2: y = [0.405, 0.133, 0.338]      (3 dims, back to original)
```

**Notice:** Only neurons 1 and 3 contributed to the output (they "fired").
Neurons 0 and 2 were blocked by ReLU.

---

### Why This Matters

The MLP can learn different behaviors for different inputs:

```
Input A → activates neurons {1, 3, 7}    → output A'
Input B → activates neurons {2, 5, 9}    → output B'
Input C → activates neurons {1, 5, 7}    → output C'
```

Different activation patterns = different transformations.

This is impossible with just linear layers (they'd always do the same transformation).

---

### Real Transformer Dimensions

| Component | Small Model | Large Model |
|-----------|-------------|-------------|
| Input dim (d_model) | 768 | 4096 |
| Hidden dim (4×) | 3072 | 16384 |
| W1 size (hidden × input) | 3072 × 768 | 16384 × 4096 |
| W2 size (output × hidden) | 768 × 3072 | 4096 × 16384 |
| Parameters per MLP | ~4.7M | ~134M |

---

### Our Interpretable Version

In our playground, we replace random W1 with meaningful centroids:

```
W1 = [animal_centroid,    ← Row 0: fires for cat, dog, bird...
      action_centroid,    ← Row 1: fires for run, jump, eat...
      emotion_centroid,   ← Row 2: fires for happy, sad, angry...
      place_centroid,     ← Row 3: fires for city, park, home...
      object_centroid,    ← Row 4: fires for book, chair, car...
      abstract_centroid]  ← Row 5: fires for time, truth, idea...

h = ReLU(W1 · x)
```

Each element of `h` now means: "how much does input x match this category?"

**This is the same math** — we just chose W1 weights that we can interpret.

---

## What Does This Teach Us?

### MLPs in Real Transformers

In trained models, MLPs learn to detect features that are useful for the task:

| Learned Neuron | What It Detects |
|----------------|-----------------|
| Neuron 42 | "This is a capital city" |
| Neuron 137 | "This is followed by a verb" |
| Neuron 891 | "This is a person's name" |

These aren't hand-crafted—they emerge from training!

### MLPs as "Memory"

Research shows MLPs store factual knowledge:

```
Input: embedding for "Paris"
Hidden neuron fires: "capital city detected"
Output projection: retrieves "France"-like features
```

This is why editing facts in LLMs often involves modifying MLP weights.

---

## Position-Wise Processing

**Key insight:** MLP processes each token **independently**.

```
Token 1 → MLP → Output 1
Token 2 → MLP → Output 2  (no interaction!)
Token 3 → MLP → Output 3
```

Same weights, but no mixing between positions. That's attention's job!

---

## Quick Reference

### Commands

```bash
# Feature detection
cargo run -- feature-demo cat
cargo run -- feature-demo "happy cat"

# Activation comparison
cargo run -- nonlinearity-demo cat

# Full pipeline
cargo run -- pipeline "The happy cat sat quietly"

# Help
cargo run -- help
```

### Our 6 Feature Detectors

| Neuron | Seed Words (sample) |
|--------|---------------------|
| Animal | cat, dog, bird, fish, lion, tiger... |
| Action | run, jump, walk, eat, sleep, talk... |
| Emotion | happy, sad, angry, excited, scared... |
| Place | city, country, house, building, school... |
| Object | book, table, chair, car, phone... |
| Abstract | time, truth, idea, thought, freedom... |

---

## Prerequisites

GloVe embeddings (symlinked from attention-playground):

```bash
# If not already downloaded:
cd ../attention-playground
curl -L -o data/glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip
unzip data/glove.6B.zip -d data/ glove.6B.50d.txt
rm data/glove.6B.zip
```

---

## Summary

| Question | Answer |
|----------|--------|
| What does MLP do? | Detects features in the representation |
| How does it do it? | Dot product with learned templates + activation |
| Why non-linearity? | Without it, layers collapse; enables feature detection |
| Position-wise? | Yes—each token processed independently |
| With attention? | Attention mixes, then MLP detects features in the mix |

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original transformer paper
- [GELU Paper](https://arxiv.org/abs/1606.08415) — Gaussian Error Linear Units
- [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913) — MLP as memory
