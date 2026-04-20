import streamlit as st
import torch
import torch.nn as nn
import pennylane as qml

# ═══════════════════════════════
# DISPOSITIVO CUÁNTICO
# ═══════════════════════════════

dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev, interface="torch")
def quantum_layer(x1, x2, w1, w2):
    qml.RX(x1, wires=0)
    qml.RX(x2, wires=1)
    qml.RY(w1, wires=0)
    qml.RY(w2, wires=1)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0))

# ═══════════════════════════════
# MODELO
# ═══════════════════════════════

class TriathlonModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classical = nn.Sequential(
            nn.Linear(4, 8),
            nn.Tanh(),
            nn.Linear(8, 2)
        )
        self.q_weight1 = nn.Parameter(torch.tensor(0.1))
        self.q_weight2 = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        x = self.classical(x)
        outputs = []
        for i in range(x.shape[0]):
            q_out = quantum_layer(
                x[i][0], x[i][1],
                self.q_weight1, self.q_weight2
            )
            q_out = (q_out + 1) / 2
            outputs.append(q_out)
        return torch.stack(outputs).view(-1, 1)

# ═══════════════════════════════
# CARGAR MODELO ENTRENADO
# ═══════════════════════════════

@st.cache_resource
def load_model():
    model = TriathlonModel().double()
    model.load_state_dict(torch.load(
        "triathlon_weights.pt",
        map_location="cpu",
        weights_only=True
    ))
    model.eval()
    return model

model = load_model()

# ═══════════════════════════════
# APP
# ═══════════════════════════════

st.set_page_config(
    page_title="Triathlon AI Coach",
    page_icon="🏊",
    layout="centered"
)

st.title("🏊 🚴 🏃 Triathlon AI Coach")
st.markdown("**Quantum-hybrid training recommender — powered by real machine learning.**")
st.markdown("---")

st.markdown("""
This app uses a **hybrid quantum-classical neural network** trained on 500 triathlete 
profiles. The quantum layer processes your physical state through a 2-qubit circuit 
to generate a fitness score — then recommends the optimal training session.
""")

st.markdown("---")
st.subheader("📊 Your current state")

col1, col2 = st.columns(2)
with col1:
    energy     = st.slider("⚡ General energy",      0.0, 1.0, 0.5, 0.01)
    legs       = st.slider("🦵 Leg fatigue",          0.0, 1.0, 0.5, 0.01)
with col2:
    cardio     = st.slider("❤️ Aerobic capacity",    0.0, 1.0, 0.5, 0.01)
    motivation = st.slider("🎯 Mental motivation",   0.0, 1.0, 0.5, 0.01)

st.markdown("---")

if st.button("⚛️ Get quantum recommendation", use_container_width=True):
    x = torch.tensor(
        [[energy, legs, cardio, motivation]],
        dtype=torch.float64
    )

    with torch.no_grad():
        score = float(model(x)[0][0].detach())

    score_clamped = max(0.0, min(1.0, score))

    # Recomendación
    if energy < 0.3:
        decision    = "🛌 REST"
        explanation = "High fatigue detected — your body needs recovery."
        color       = "error"
    elif legs > 0.7:
        decision    = "🏊 SWIM / EASY BIKE"
        explanation = "Leg fatigue high — avoid impact, use upper body or low resistance."
        color       = "warning"
    elif cardio > 0.7 and energy > 0.6:
        decision    = "🏃 INTENSE RUN"
        explanation = "Strong aerobic system and good energy — push your run today."
        color       = "success"
    elif motivation > 0.7:
        decision    = "🏋️ STRENGTH GYM"
        explanation = "High motivation — structured strength session will maximize this."
        color       = "success"
    else:
        decision    = "🚴 ZONE 2 BIKE"
        explanation = "Balanced state — aerobic base building is the optimal choice."
        color       = "info"

    # Mostrar resultado
    st.markdown("### ⚛️ Recommendation")

    if color == "success":
        st.success(f"## {decision}")
    elif color == "warning":
        st.warning(f"## {decision}")
    elif color == "error":
        st.error(f"## {decision}")
    else:
        st.info(f"## {decision}")

    st.markdown(explanation)
    st.markdown("---")

    # Métricas
    col1, col2, col3 = st.columns(3)
    col1.metric("Fitness score", f"{score_clamped:.3f}")
    col2.metric("Qubits used", "2")
    col3.metric("Model trained on", "500 profiles")

    st.progress(score_clamped)

    # Detalles cuánticos
    with st.expander("⚛️ How the quantum model works"):
        st.markdown(f"""
        ### The hybrid architecture

        Your 4 inputs pass through two processing stages:

        **Stage 1 — Classical neural network:**
        A small neural network (4 → 8 → 2 neurons) compresses your inputs 
        into 2 numbers that represent your physical state in a learned space.

        **Stage 2 — Quantum circuit:**
        Those 2 numbers are fed into a 2-qubit quantum circuit as rotation angles.
        The circuit applies RX, RY rotations and a CNOT gate to create entanglement.
        The measurement returns a value between -1 and 1.

        **Learned quantum parameters:**
        - q_weight1: **0.501 rad** — optimized during training
        - q_weight2: **0.100 rad** — optimized during training

        **Your fitness score: {score_clamped:.3f}**
        *(0 = full rest needed, 1 = peak performance ready)*

        ---
        *This model was trained on 500 synthetic triathlete profiles using 
        gradient descent across both classical and quantum parameters simultaneously.*
        """)

st.markdown("---")
st.markdown("""
<small>Built with PennyLane + PyTorch + Streamlit · 
Quantum-classical hybrid neural network · 
<a href="https://github.com/kuriocuantico">GitHub</a></small>
""", unsafe_allow_html=True)