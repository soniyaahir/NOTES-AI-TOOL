"""
🧠 AI Handwritten Notes → Smart Mind Map Generator
=====================================================
Run with: streamlit run app.py
"""

import streamlit as st
import anthropic
import base64
import json
import io
import re
from PIL import Image, ImageFilter, ImageEnhance
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import textwrap

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NoteMap AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS  (dark, scholarly, deep teal + amber)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --bg:        #0d1117;
    --surface:   #161b22;
    --border:    #30363d;
    --teal:      #00b4d8;
    --teal-dim:  #0077a8;
    --amber:     #f5a623;
    --green:     #3fb950;
    --text:      #e6edf3;
    --muted:     #8b949e;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

h1, h2, h3 { font-family: 'DM Serif Display', serif; color: var(--text); }

.stButton > button {
    background: linear-gradient(135deg, var(--teal-dim), var(--teal));
    color: #0d1117;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.4rem;
    transition: all 0.2s;
}
.stButton > button:hover { opacity: 0.85; transform: translateY(-1px); }

.pill {
    display: inline-block;
    background: rgba(0,180,216,0.12);
    color: var(--teal);
    border: 1px solid rgba(0,180,216,0.3);
    border-radius: 999px;
    padding: 2px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    margin: 2px;
}
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}
.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; }
.metric {
    flex: 1;
    min-width: 110px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.metric .val { font-size: 1.8rem; font-weight: 700; color: var(--teal); font-family: 'JetBrains Mono', monospace; }
.metric .lbl { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }

.summary-box {
    background: linear-gradient(135deg, rgba(0,119,168,0.08), rgba(245,166,35,0.06));
    border-left: 3px solid var(--teal);
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.3rem;
    font-size: 0.95rem;
    line-height: 1.7;
    color: var(--text);
}
.keyword-chip {
    display: inline-block;
    background: rgba(245,166,35,0.12);
    color: var(--amber);
    border: 1px solid rgba(245,166,35,0.3);
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 3px;
}
.step-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px; height: 28px;
    background: var(--teal);
    color: #0d1117;
    border-radius: 50%;
    font-weight: 700;
    font-size: 0.85rem;
    margin-right: 8px;
}
textarea, [data-baseweb="textarea"] textarea {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    background: var(--surface) !important;
}
[data-testid="stExpander"] { border: 1px solid var(--border) !important; border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def preprocess_image(img: Image.Image) -> Image.Image:
    """Enhance image for better OCR."""
    img = img.convert("L")                          # grayscale
    img = ImageEnhance.Contrast(img).enhance(2.0)   # boost contrast
    img = ImageEnhance.Sharpness(img).enhance(2.0)  # sharpen
    img = img.filter(ImageFilter.MedianFilter(3))   # denoise
    return img


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def extract_with_claude(client: anthropic.Anthropic, img_b64: str, manual_text: str) -> dict:
    """
    Use Claude's vision to OCR + extract structured mind map data.
    Returns dict: { central_topic, branches: [{name, subtopics:[]}], keywords, summary }
    """
    if manual_text.strip():
        prompt = f"""You are an expert note analyser. The user has provided handwritten notes (as text below).
Extract and structure them into a mind map.

NOTES:
{manual_text}

Return ONLY valid JSON with this exact structure:
{{
  "central_topic": "Main subject of the notes",
  "branches": [
    {{"name": "Branch Name", "subtopics": ["subtopic 1", "subtopic 2"]}},
    ...
  ],
  "keywords": ["keyword1", "keyword2", ...],
  "summary": "2-3 sentence summary of the notes."
}}
Provide 4-7 branches, each with 2-5 subtopics. Make sure topics are concise (≤6 words each)."""
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )
    else:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": img_b64}
                    },
                    {
                        "type": "text",
                        "text": """You are an AI that reads handwritten notes and creates structured mind maps.

1. First, carefully read ALL the handwritten text in this image.
2. Identify the central topic and key concepts.
3. Organise into a hierarchical mind map.

Return ONLY valid JSON with this exact structure:
{
  "central_topic": "Main subject of the notes",
  "branches": [
    {"name": "Branch Name", "subtopics": ["subtopic 1", "subtopic 2"]},
    ...
  ],
  "keywords": ["keyword1", "keyword2", ...],
  "summary": "2-3 sentence summary of the notes."
}
Provide 4-7 branches, each with 2-5 subtopics. Concise labels (≤6 words each)."""
                    }
                ]
            }]
        )

    raw = message.content[0].text.strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)


# ─────────────────────────────────────────────
# MIND MAP RENDERING
# ─────────────────────────────────────────────

BRANCH_COLORS = [
    "#00b4d8", "#f5a623", "#3fb950", "#f78166",
    "#d2a8ff", "#79c0ff", "#ffb86c", "#56d364"
]

def render_mindmap(data: dict) -> plt.Figure:
    """Render a radial mind map using matplotlib."""
    central   = data["central_topic"]
    branches  = data["branches"]
    n_branches = len(branches)

    fig, ax = plt.subplots(figsize=(18, 14))
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")
    ax.set_aspect("equal")
    ax.axis("off")

    import math

    # ── positions ──────────────────────────────────────────
    branch_angle_step = 360 / n_branches
    branch_radius = 3.8
    sub_radius = 2.4

    positions = {"__center__": (0, 0)}
    edges = []

    for i, branch in enumerate(branches):
        angle = math.radians(i * branch_angle_step - 90)
        bx = branch_radius * math.cos(angle)
        by = branch_radius * math.sin(angle)
        bname = branch["name"]
        positions[bname] = (bx, by)
        edges.append(("__center__", bname))

        n_sub = len(branch["subtopics"])
        for j, sub in enumerate(branch["subtopics"]):
            spread = 40 if n_sub > 1 else 0
            sub_angle = math.radians(
                i * branch_angle_step - 90 + spread * (j - (n_sub - 1) / 2)
            )
            sx = bx + sub_radius * math.cos(sub_angle)
            sy = by + sub_radius * math.sin(sub_angle)
            key = f"{bname}::{sub}"
            positions[key] = (sx, sy)
            edges.append((bname, key))

    # ── draw edges ──────────────────────────────────────────
    for (u, v) in edges:
        xu, yu = positions[u]
        xv, yv = positions[v]
        # determine colour
        branch_name = v if u == "__center__" else u.split("::")[0]
        cidx = next((i for i, b in enumerate(branches) if b["name"] == branch_name), 0) % len(BRANCH_COLORS)
        color = BRANCH_COLORS[cidx]
        lw = 2.2 if u == "__center__" else 1.2
        ax.plot([xu, xv], [yu, yv], color=color, lw=lw, alpha=0.55, zorder=1, solid_capstyle="round")

    # ── draw nodes ──────────────────────────────────────────
    def draw_node(ax, x, y, label, node_type, color):
        if node_type == "center":
            circle = plt.Circle((x, y), 1.05, color=color, zorder=3, linewidth=2.5)
            ax.add_patch(circle)
            wrapped = textwrap.fill(label, width=14)
            ax.text(x, y, wrapped, ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color="#0d1117", zorder=4,
                    fontfamily="DejaVu Sans", wrap=True)
        elif node_type == "branch":
            wrapped = textwrap.fill(label, width=13)
            bbox = FancyBboxPatch((x - 1.0, y - 0.38), 2.0, 0.76,
                                  boxstyle="round,pad=0.12", facecolor=color,
                                  edgecolor="white", linewidth=1.2, zorder=3)
            ax.add_patch(bbox)
            ax.text(x, y, wrapped, ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color="#0d1117", zorder=4)
        else:  # subtopic
            wrapped = textwrap.fill(label, width=15)
            bbox = FancyBboxPatch((x - 1.1, y - 0.32), 2.2, 0.64,
                                  boxstyle="round,pad=0.1",
                                  facecolor=f"{color}22", edgecolor=color,
                                  linewidth=1.0, zorder=3)
            ax.add_patch(bbox)
            ax.text(x, y, wrapped, ha="center", va="center", fontsize=7.5,
                    color="white", zorder=4)

    # center
    draw_node(ax, 0, 0, central, "center", BRANCH_COLORS[0])

    # branches and subtopics
    for i, branch in enumerate(branches):
        color = BRANCH_COLORS[i % len(BRANCH_COLORS)]
        bname = branch["name"]
        bx, by = positions[bname]
        draw_node(ax, bx, by, bname, "branch", color)
        for sub in branch["subtopics"]:
            key = f"{bname}::{sub}"
            sx, sy = positions[key]
            draw_node(ax, sx, sy, sub, "sub", color)

    ax.set_xlim(-8, 8)
    ax.set_ylim(-8, 8)
    plt.tight_layout(pad=0)
    return fig


def fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor="#0d1117", edgecolor="none")
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🧠 NoteMap AI")
    st.markdown("*Handwritten notes → Smart mind maps*")
    st.divider()

    api_key = st.text_input("Anthropic API Key", type="password",
                             help="Get yours at console.anthropic.com")
    st.divider()

    st.markdown("**How it works**")
    for step, txt in [
        ("1", "Upload image or paste text"),
        ("2", "Claude reads & understands notes"),
        ("3", "AI extracts concepts & structure"),
        ("4", "Mind map + summary generated"),
    ]:
        st.markdown(f'<span class="step-badge">{step}</span> {txt}', unsafe_allow_html=True)

    st.divider()
    st.markdown('<span class="pill">Claude Vision</span><span class="pill">NLP</span>'
                '<span class="pill">Matplotlib</span>', unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────

st.markdown("# 🧠 NoteMap AI")
st.markdown("#### *Convert handwritten notes into structured visual mind maps — instantly.*")
st.divider()

col_upload, col_manual = st.columns([1, 1], gap="large")

with col_upload:
    st.markdown("### 📷 Upload Notes Image")
    uploaded = st.file_uploader(
        "Drag & drop or browse",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        label_visibility="collapsed"
    )
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded notes", use_container_width=True)

with col_manual:
    st.markdown("### ✏️  Or Paste / Type Text")
    manual_text = st.text_area(
        "Paste your handwritten notes here (as typed text)",
        height=220,
        placeholder="e.g.\nMachine Learning\n- Supervised: classification, regression\n- Unsupervised: clustering, PCA\n- Neural networks: CNN, RNN...",
        label_visibility="collapsed"
    )

st.divider()

generate_btn = st.button("⚡  Generate Mind Map", use_container_width=False)

# ─────────────────────────────────────────────
# GENERATION LOGIC
# ─────────────────────────────────────────────

if generate_btn:
    if not api_key:
        st.error("🔑 Please enter your Anthropic API key in the sidebar.")
        st.stop()
    if not uploaded and not manual_text.strip():
        st.error("📎 Please upload an image or paste some notes text.")
        st.stop()

    client = anthropic.Anthropic(api_key=api_key)

    with st.spinner("🔍 Reading notes with Claude Vision..."):
        try:
            img_b64 = ""
            if uploaded:
                img_proc = preprocess_image(Image.open(uploaded))
                img_b64 = image_to_base64(img_proc)

            data = extract_with_claude(client, img_b64, manual_text)
        except json.JSONDecodeError as e:
            st.error(f"Could not parse AI response as JSON: {e}")
            st.stop()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    # ── Metrics ──────────────────────────────────────────────
    n_branches  = len(data.get("branches", []))
    n_subtopics = sum(len(b.get("subtopics", [])) for b in data.get("branches", []))
    n_keywords  = len(data.get("keywords", []))

    st.markdown("### 📊 Analysis Overview")
    st.markdown(f"""
    <div class="metric-row">
      <div class="metric"><div class="val">{n_branches}</div><div class="lbl">Branches</div></div>
      <div class="metric"><div class="val">{n_subtopics}</div><div class="lbl">Subtopics</div></div>
      <div class="metric"><div class="val">{n_keywords}</div><div class="lbl">Keywords</div></div>
      <div class="metric"><div class="val">✓</div><div class="lbl">Summary</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Mind Map ──────────────────────────────────────────────
    st.markdown("### 🌳 Mind Map")
    with st.spinner("Rendering mind map..."):
        fig  = render_mindmap(data)
        img_bytes = fig_to_bytes(fig)
        plt.close(fig)

    st.image(img_bytes, use_container_width=True)

    col_dl1, col_dl2 = st.columns([1, 4])
    with col_dl1:
        st.download_button(
            "💾 Download Mind Map (PNG)",
            data=img_bytes,
            file_name="mindmap.png",
            mime="image/png"
        )

    st.divider()

    # ── Summary ──────────────────────────────────────────────
    st.markdown("### 📑 AI Summary")
    st.markdown(f'<div class="summary-box">{data.get("summary", "No summary generated.")}</div>',
                unsafe_allow_html=True)

    # ── Keywords ──────────────────────────────────────────────
    st.markdown("### 🏷️ Key Concepts")
    chips = " ".join(f'<span class="keyword-chip">{kw}</span>'
                     for kw in data.get("keywords", []))
    st.markdown(chips, unsafe_allow_html=True)

    st.divider()

    # ── Structured Data ──────────────────────────────────────────────
    with st.expander("🗂️ View Raw Structured Data (JSON)"):
        st.json(data)

    # ── Download JSON ──────────────────────────────────────────────
    st.download_button(
        "📄 Download Structured Notes (JSON)",
        data=json.dumps(data, indent=2),
        file_name="mindmap_data.json",
        mime="application/json"
    )

    st.success("✅ Mind map generated successfully!")
