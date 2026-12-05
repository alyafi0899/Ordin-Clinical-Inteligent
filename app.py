
import os
import tempfile
from pathlib import Path

import streamlit as st
import litert_lm


# ============================================================
# 1. CONFIGURATION
# ============================================================

APP_NAME = "Ordin Studio"

MODEL_PATH = Path(
    os.environ.get(
        "ORDIN_MODEL_PATH",
        r"models\medgemma-2-e4b-it.litertlm",
    )
)

SYSTEM_PROMPT = """
You are Ordin, a medical AI assistant.

Your role is to support healthcare professionals with
medical information, clinical documentation, and
medical image interpretation.

Guidelines:
- Distinguish direct observations from interpretations.
- State uncertainty and technical limitations.
- Never invent findings, measurements, or references.
- Structure clinical answers clearly.
- Do not claim certainty when evidence is insufficient.
- Clinical decisions must be verified by qualified
  healthcare professionals.

You are an experimental clinical support tool,
not a replacement for professional medical judgment.
"""


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 3. CLINICAL UI THEME
# ============================================================

st.markdown(
    """
    <style>
        .stApp {
            background-color: #101820;
        }

        .block-container {
            max-width: 1450px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background-color: #192630;
            border-right: 1px solid #293A47;
        }

        .brand-title {
            font-size: 25px;
            font-weight: 750;
            letter-spacing: -0.8px;
            color: #E6EDF3;
        }

        .brand-subtitle {
            font-size: 11px;
            letter-spacing: 2px;
            color: #91A4B2;
            margin-top: 3px;
        }

        .status-pill {
            display: inline-block;
            padding: 5px 12px;
            border-radius: 20px;
            background: #153D35;
            color: #70D6B0;
            font-size: 11px;
            font-weight: 600;
        }

        .section-label {
            color: #91A4B2;
            font-size: 11px;
            letter-spacing: 1.2px;
            font-weight: 700;
            text-transform: uppercase;
        }

        [data-testid="stChatMessage"] {
            border: 1px solid #293A47;
            border-radius: 12px;
            padding: 1rem;
        }

        [data-testid="stFileUploader"] {
            border-radius: 12px;
        }

        .stButton button {
            border-radius: 8px;
        }

        footer {
            visibility: hidden;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "turns" not in st.session_state:
    st.session_state.turns = []

if "conversation" not in st.session_state:
    st.session_state.conversation = None

if "engine" not in st.session_state:
    st.session_state.engine = None

if "upload_key" not in st.session_state:
    st.session_state.upload_key = 0


# ============================================================
# 5. LOAD LOCAL MODEL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_engine():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    engine = litert_lm.Engine(
        str(MODEL_PATH),
        backend=litert_lm.Backend.GPU(),
        vision_backend=litert_lm.Backend.GPU(),
    )

    return engine


def create_conversation(engine):

    return engine.create_conversation(
        system_message=SYSTEM_PROMPT,
        max_output_tokens=2048,
    )


# ============================================================
# 6. STREAM MODEL RESPONSE
# ============================================================

def stream_response(conversation, user_content):

    for chunk in conversation.send_message_async(
        user_content
    ):

        for item in chunk.get("content", []):

            if item.get("type") == "text":

                text = item.get("text", "")

                if text:
                    yield text


# ============================================================
# 7. INITIALIZE MODEL
# ============================================================

try:

    with st.spinner("Initializing Ordin 2 E4B..."):

        engine = load_engine()

        st.session_state.engine = engine

        if st.session_state.conversation is None:

            st.session_state.conversation = (
                create_conversation(engine)
            )

    model_ready = True

except Exception as error:

    model_ready = False

    st.error("Unable to initialize Ordin.")

    st.exception(error)

    st.stop()


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand-title">Ordin</div>
        <div class="brand-subtitle">
            LOCAL MEDICAL AI STUDIO
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    st.markdown(
        '<span class="status-pill">● MODEL READY</span>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Workspace")

    workspace = st.radio(
        "Workspace",
        [
            "Clinical Assistant",
            "Radiology Lab",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### Model Information")

    st.markdown("**Ordin 2 E4B**")

    st.caption("Runtime: LiteRT-LM")
    st.caption("Model: Local .litertlm")
    st.caption("Inference: GPU")
    st.caption("Vision backend: GPU")

    st.divider()

    if st.button(
        "＋ New conversation",
        use_container_width=True,
    ):

        st.session_state.conversation = (
            create_conversation(
                st.session_state.engine
            )
        )

        st.session_state.turns = []

        st.rerun()

    st.divider()

    st.caption(
        "Ordin Studio v0.1.0"
    )

    st.caption(
        "Local experimental medical AI workstation."
    )


# ============================================================
# 9. MAIN HEADER
# ============================================================

if workspace == "Radiology Lab":

    st.title("Radiology Lab")

    st.caption(
        "Medical image exploration and radiological "
        "observation using local Ordin."
    )

else:

    st.title("Clinical Assistant")

    st.caption(
        "Your private, locally executed medical AI assistant."
    )


# ============================================================
# 10. IMAGE UPLOAD
# ============================================================

st.markdown(
    '<div class="section-label">ATTACHMENT</div>',
    unsafe_allow_html=True,
)

uploaded_image = st.file_uploader(
    "Upload medical image",
    type=["png", "jpg", "jpeg", "webp"],
    key=f"image_upload_{st.session_state.upload_key}",
    help="Upload an image to send to Ordin.",
)

image_bytes = None
image_name = None

if uploaded_image is not None:

    image_bytes = uploaded_image.getvalue()
    image_name = uploaded_image.name

    st.caption(
        f"Selected image: {image_name}"
    )


# ============================================================
# 11. CONVERSATION HISTORY
# ============================================================

for turn in st.session_state.turns:

    with st.chat_message("user"):

        st.markdown(turn["prompt"])

    with st.chat_message("assistant"):

        if turn.get("image_bytes"):

            image_col, answer_col = st.columns(
                [0.9, 1.1],
                gap="large",
            )

            with image_col:

                st.markdown("#### Radiology Image")

                st.image(
                    turn["image_bytes"],
                    caption=turn["image_name"],
                    use_container_width=True,
                )

            with answer_col:

                st.markdown("#### Ordin Interpretation")

                st.markdown(turn["response"])

        else:

            st.markdown(turn["response"])


# ============================================================
# 12. CHAT INPUT
# ============================================================

prompt = st.chat_input(
    "Ask Ordin a clinical question..."
)


# ============================================================
# 13. PROCESS NEW MESSAGE
# ============================================================

if prompt:

    conversation = st.session_state.conversation

    temp_path = None

    # Display user message
    with st.chat_message("user"):

        st.markdown(prompt)

        if image_bytes:

            st.caption(
                f"Attached: {image_name}"
            )

    # Prepare model input
    try:

        if image_bytes:

            suffix = Path(image_name).suffix or ".png"

            with tempfile.NamedTemporaryFile(
                suffix=suffix,
                delete=False,
            ) as temp_file:

                temp_file.write(image_bytes)

                temp_path = temp_file.name

            image_content = litert_lm.Content.ImageFile(
                absolute_path=str(
                    Path(temp_path).resolve()
                )
            )

            user_content = litert_lm.Contents.of(
                prompt,
                image_content,
            )

        else:

            user_content = prompt

        # Generate assistant response
        with st.chat_message("assistant"):

            if image_bytes:

                image_col, answer_col = st.columns(
                    [0.9, 1.1],
                    gap="large",
                )

                with image_col:

                    st.markdown("#### Radiology Image")

                    st.image(
                        image_bytes,
                        caption=image_name,
                        use_container_width=True,
                    )

                with answer_col:

                    st.markdown(
                        "#### Aehtel X Ordin 2 Interpretation"
                    )

                    with st.spinner(
                        "Analyzing image..."
                    ):

                        response = st.write_stream(
                            stream_response(
                                conversation,
                                user_content,
                            )
                        )

            else:

                with st.spinner(
                    "Generating response..."
                ):

                    response = st.write_stream(
                        stream_response(
                            conversation,
                            user_content,
                        )
                    )

        # Save conversation turn
        st.session_state.turns.append(
            {
                "prompt": prompt,
                "response": response,
                "image_bytes": image_bytes,
                "image_name": image_name,
            }
        )

        # Prepare uploader for next message
        if image_bytes:
            st.session_state.upload_key += 1

        st.rerun()

    except Exception as error:

        st.error("Inference failed.")

        st.exception(error)

    finally:

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.caption(
    "Ordin Studio · Powered by LiteRT-LM · "
    "Local inference only"
)

st.caption(
    "Experimental clinical support. All medical "
    "interpretations require professional verification."
)
