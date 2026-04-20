🧠 Triathlon Quantum AI Coach
🏊🚴🏃 From indecision to quantum-assisted training

Some days, the hardest part of training is not the workout itself — it's deciding what to do.

You wake up feeling tired, maybe slightly motivated, maybe not.
Your legs are heavy, your mind is uncertain, and you ask yourself:

Should I run? Swim? Rest? Push harder or recover?

This project was born from that exact moment of friction —
the gap between subjective feeling and objective decision-making.

⚛️ Project Overview

This application implements a hybrid classical–quantum neural network to generate personalized triathlon training recommendations based on the athlete’s current physiological and mental state.

The system takes as input:

Energy level
Muscular fatigue
Cardiovascular readiness
Motivation

and outputs a training recommendation supported by a learned fitness score.

🧩 Architecture

The model combines:

1. Classical Layer (Feature Compression)

A small feedforward neural network:

4 → 8 → 2

This stage learns a compact latent representation of the athlete’s condition.

2. Quantum Layer (PennyLane)

The compressed features are mapped into a 2-qubit variational quantum circuit using PennyLane.

Circuit design:
Angle embedding via RX rotations
Trainable RY rotations (quantum parameters)
Entanglement via CNOT gate
Measurement: ⟨Z⟩ expectation value

This quantum node is defined as a differentiable QNode and integrated directly with PyTorch.

Classical NN → Latent vector (2D)
         ↓
Quantum circuit (2 qubits)
         ↓
Expectation value → Fitness score
🔬 Why Quantum?

The quantum layer introduces:

Non-linear transformations via unitary operations
Entanglement, capturing feature correlations not easily modeled classically
A trainable variational circuit, optimized via gradient descent

Using PennyLane, the quantum circuit is fully differentiable and trained jointly with the classical network — enabling a true hybrid learning system.

📊 Output

The model produces a fitness score ∈ [0,1], which is then mapped to actionable recommendations:

🛌 Rest
🏊 Swim / recovery
🚴 Zone 2 cycling
🏃 Intense run
🏋️ Strength training

This bridges the gap between data-driven inference and human decision-making.

🚀 Deployment

The model is deployed as an interactive app using Streamlit, allowing real-time user input and instant recommendations.

📈 Scalability & Future Work

This project is intentionally minimal (2 qubits), but the architecture can scale:

🔹 More qubits
Encode higher-dimensional latent spaces
Increase representational capacity
🔹 Deeper circuits
Multiple variational layers
Stronger entanglement structures
🔹 Real quantum hardware
Deployment on NISQ devices via PennyLane plugins
Study noise impact on decision-making
🔹 Personalized models
Train per athlete
Incorporate wearable / real-world data
🌍 Vision

This project explores how quantum machine learning can move beyond theory and into real-world applications — even in something as human and everyday as deciding how to train.

It’s not just about optimizing performance.
It’s about augmenting intuition with computation.

Turning “How do I feel today?” into a quantum-informed decision.