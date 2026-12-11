import numpy as np
import nibabel as nib
from skimage.transform import resize
import torch
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from model import MCDropoutUNet

st.set_page_config(page_title="Clinical AI Segmentation & Uncertainty", layout="wide")


@st.cache_resource
def load_trained_model(ckpt_path: str = "checkpoints/mc_unet.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MCDropoutUNet(in_channels=4, out_channels=1, dropout_p=0.2).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint.get("test_dice", 0.0), device


@st.cache_data
def load_sample_volume():
    data = np.load("checkpoints/test_volume_samples.npz")
    return data["images"], data["masks"]


def render_heatmap(array_2d: np.ndarray, title: str, colorscale: str = "Gray", zmin=None, zmax=None):
    fig = px.imshow(
        array_2d,
        color_continuous_scale=colorscale,
        zmin=zmin,
        zmax=zmax,
        aspect="equal",
    )
    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=14)),
        margin=dict(l=5, r=5, t=35, b=5),
        coloraxis_showscale=(colorscale != "Gray"),
    )
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return fig


st.title("Multimodal Medical Image Segmentation & Epistemic Uncertainty")
st.caption("Clinical Decision-Support Interface • Monte Carlo Dropout U-Net")

st.sidebar.header("Clinical & Model Controls")
uploaded_file = st.sidebar.file_uploader("Upload NIfTI Volume (.nii or .nii.gz)", type=["nii", "gz"])

model, test_dice, device = load_trained_model()
st.sidebar.metric("Held-Out Test Dice Score", f"{test_dice:.3f}")

if uploaded_file is not None:
    temp_path = "/tmp/uploaded_scan.nii.gz"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    vol = nib.load(temp_path).get_fdata()
    num_slices = vol.shape[2]
    slice_idx = st.sidebar.slider("Select Axial Slice (Z-axis)", 0, num_slices - 1, num_slices // 2)
    raw_slice = resize(vol[:, :, slice_idx], (128, 128), preserve_range=True)
    norm_slice = (raw_slice - raw_slice.mean()) / (raw_slice.std() + 1e-8)
    input_tensor = torch.from_numpy(np.repeat(norm_slice[None, None, ...], 4, axis=1)).float()
    gt_mask = None
    modality_view = norm_slice
else:
    images, masks = load_sample_volume()
    slice_idx = st.sidebar.slider("Select Validation Slice Index", 0, len(images) - 1, 0)
    modality_idx = st.sidebar.selectbox(
        "MRI Display Modality",
        options=[0, 1, 2, 3],
        format_func=lambda i: ["FLAIR", "T1", "T1ce", "T2"][i],
    )
    input_tensor = torch.from_numpy(images[slice_idx : slice_idx + 1]).float()
    gt_mask = masks[slice_idx, 0]
    modality_view = images[slice_idx, modality_idx]

mc_passes = st.sidebar.slider("MC Dropout Forward Passes (T)", min_value=10, max_value=50, value=15, step=5)
seg_threshold = st.sidebar.slider("Segmentation Probability Threshold", 0.1, 0.9, 0.5, 0.05)
unc_threshold = st.sidebar.slider("Uncertainty Alert Threshold (Entropy)", 0.1, 0.9, 0.45, 0.05)

mean_probs, entropy = model.predict_with_uncertainty(input_tensor.to(device), num_passes=mc_passes)
prob_map = mean_probs[0, 0].cpu().numpy()
unc_map = entropy[0, 0].cpu().numpy()

pred_mask = (prob_map >= seg_threshold).astype(np.float32)
low_conf_mask = (unc_map >= unc_threshold).astype(np.float32)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Predicted Lesion Area (px)", int(pred_mask.sum()))
col_m2.metric("Mean Slice Uncertainty", f"{unc_map.mean():.3f}")
col_m3.metric("Flagged Uncertain Pixels", int(low_conf_mask.sum()))

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.plotly_chart(render_heatmap(modality_view, "1. Input Scan Slice", "Gray"), use_container_width=True)

with c2:
    fig_seg = render_heatmap(modality_view, "2. Predicted Mask vs. Ground Truth", "Gray")
    fig_seg.add_trace(
        go.Contour(
            z=pred_mask,
            showscale=False,
            contours=dict(start=0.5, end=0.5, coloring="lines"),
            line=dict(color="#FF4B4B", width=2.5),
            name="Prediction",
        )
    )
    if gt_mask is not None:
        fig_seg.add_trace(
            go.Contour(
                z=gt_mask,
                showscale=False,
                contours=dict(start=0.5, end=0.5, coloring="lines"),
                line=dict(color="#00CC96", width=2, dash="dash"),
                name="Ground Truth",
            )
        )
    st.plotly_chart(fig_seg, use_container_width=True)

with c3:
    st.plotly_chart(
        render_heatmap(unc_map, "3. Epistemic Uncertainty (Entropy)", "Inferno", zmin=0.0, zmax=1.0),
        use_container_width=True,
    )

with c4:
    fig_flag = render_heatmap(modality_view, "4. Low-Confidence Flagged Regions", "Gray")
    masked_alert = np.where(low_conf_mask > 0, unc_map, np.nan)
    fig_flag.add_trace(
        go.Heatmap(
            z=masked_alert,
            colorscale=[[0, "rgba(255, 193, 7, 0.55)"], [1, "rgba(255, 0, 85, 0.85)"]],
            showscale=False,
        )
    )
    st.plotly_chart(fig_flag, use_container_width=True)

if low_conf_mask.sum() > 0:
    st.warning(
        f"**Clinical Review Recommended:** {int(low_conf_mask.sum())} pixels exceed the "
        f"uncertainty threshold ({unc_threshold:.2f}). Highlighted zones in Panel 4 indicate high epistemic variance across {mc_passes} MC passes."
    )
else:
    st.success("**High Model Confidence:** No regions exceed the selected uncertainty threshold.")
