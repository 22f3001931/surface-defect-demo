import os
import time

os.environ.setdefault("MAX_CACHED_MODELS", "2")        # the free host has little RAM: keep at most 2 models in memory

import cv2
import numpy as np
import streamlit as st

import postproc as pp_
from postproc import CLASSES, COLORS, H, W

st.set_page_config(page_title="Surface defect segmentation", page_icon="🔍", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
EX_DIR = os.path.join(HERE, "examples")
EXAMPLES = sorted(f for f in os.listdir(EX_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))) if os.path.isdir(EX_DIR) else []


@st.cache_resource(show_spinner="Loading the model ...")
def load_backend():
    import inference
    return inference, inference.preload()


try:
    inference, N_MODELS = load_backend()
    LOAD_ERROR = None if N_MODELS else "No model weights found in ./weights (run convert_weights.py and commit the weights folder)."
except Exception as e:                                  # keep the page alive and explain what is wrong
    inference, N_MODELS, LOAD_ERROR = None, 0, f"{type(e).__name__}: {e}"
PP = pp_.load_pp()
MODES = list(inference.MODES) if inference else ["Fast: 1 model, no flip TTA"]

st.title("Industrial surface defect segmentation")
st.write("Upload a steel-strip image (800x128 px). The model finds **where** each of the four anomaly types "
         "(`defect_a` ... `defect_d`) is, pixel by pixel. U-Net with a ResNet34 encoder, input upscaled 2x, "
         "ensemble of 5-fold models (Kaggle leaderboard 0.71662).")
if LOAD_ERROR:
    st.error(f"Model not loaded: {LOAD_ERROR}")

left, right = st.columns([1, 2])
with left:
    up = st.file_uploader("Strip image", type=["jpg", "jpeg", "png"])
    ex = st.selectbox("...or pick an example", ["(none)"] + EXAMPLES) if EXAMPLES else "(none)"
    mode = st.radio("Speed / accuracy", MODES, help="Fast is a few seconds on the free host; Full runs every model with flip views and can take minutes.")
    run = st.button("Find defects", type="primary", disabled=bool(LOAD_ERROR))

if run:
    st.session_state.pop("result", None)
    if up is not None:
        raw, name = np.frombuffer(up.getvalue(), np.uint8), up.name
    elif ex != "(none)":
        raw, name = np.fromfile(os.path.join(EX_DIR, ex), np.uint8), ex
    else:
        raw, name = None, None
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw is not None else None
    if raw is None:
        st.warning("Please upload a strip image or pick an example first.")
    elif img is None:
        st.error("This file could not be read as an image (use .jpg or .png).")
    else:
        note = ""
        h0, w0 = img.shape[:2]
        if (w0, h0) != (W, H):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if w0 * h0 > W * H else cv2.INTER_LINEAR)
            note = f"Input was {w0}x{h0}px and was resized to the {W}x{H}px the model was trained on."
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bar = st.progress(0.0, text="Running the model ...")
        try:
            t0 = time.time()
            P, C, info = inference.predict_probs(rgb, mode, progress=lambda f: bar.progress(min(f, 1.0), text="Running the model ..."))
            masks = pp_.apply_pp(P, C, PP)
            dt = time.time() - t0
            image_id = os.path.splitext(os.path.basename(name))[0]
            st.session_state["result"] = dict(
                overlay=pp_.make_overlay(rgb, masks), summary=pp_.summary_markdown(masks, note),
                table=pp_.result_table(P, C, masks), maps=pp_.make_heatmaps(P), image_id=image_id,
                csv=pp_.submission_frame(image_id, masks).to_csv(index=False),
                info=f"{info['models']} model(s) x {info['views']} view(s), {dt:.1f} s")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
        finally:
            bar.empty()

res = st.session_state.get("result")
with right:
    if res:
        st.markdown(res["summary"], unsafe_allow_html=True)
        st.image(res["overlay"], caption="Prediction (red = defect_a, green = defect_b, blue = defect_c, yellow = defect_d; 2x zoom)")
        st.caption(res["info"])
if res:
    st.dataframe(res["table"], hide_index=True, width="stretch")
    with st.expander("Probability maps"):
        for img_, cap in res["maps"]:
            st.image(img_, caption=cap)
    st.download_button("Download prediction (competition submission format)", res["csv"], file_name=f"{res['image_id']}_prediction.csv", mime="text/csv")

st.caption("Peak probability = strongest pixel for that type; presence score = image-level head of the network. Post-processing thresholds were tuned per defect type on out-of-fold predictions.")
