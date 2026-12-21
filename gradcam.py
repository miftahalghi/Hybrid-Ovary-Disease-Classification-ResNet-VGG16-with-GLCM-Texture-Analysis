"""Grad-CAM explainability utilities for Dual-Branch CNN + GLCM Keras models.

Mendukung arsitektur Keras 3 / TensorFlow 2.x baik:
1. Model flat (layer Conv2D langsung berada di top-level model), maupun
2. Model dengan backbone nested (mis. VGG16 / ResNet50V2 sebagai sub-model,
   baik output 4D maupun 2D ter-pooling) menggunakan chain-rule VJP.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

DEFAULT_COLORMAP: int = cv2.COLORMAP_INFERNO
DEFAULT_ALPHA: float = 0.45

COLORMAP_OPTIONS: dict[str, int] = {
    "Inferno (Aksesibel — Default)": cv2.COLORMAP_INFERNO,
    "Viridis (Aksesibel)": cv2.COLORMAP_VIRIDIS,
    "Cividis (Ramah Buta Warna)": cv2.COLORMAP_CIVIDIS,
    "Jet (Klasik)": cv2.COLORMAP_JET,
}

_CONV_LAYER_NAMES = (
    "Conv2D",
    "SeparableConv2D",
    "DepthwiseConv2D",
)

_ACT_LAYER_NAMES = (
    "ReLU",
    "Activation",
)


def _is_spatial_4d(shape: Any) -> bool:
    """Cek apakah shape tensor adalah 4D spasial (batch, H, W, C) dengan H>1 dan W>1."""
    if shape is None:
        return False
    if isinstance(shape, list):
        return False
    try:
        dims = tuple(shape)
    except TypeError:
        return False
    if len(dims) != 4:
        return False
    h, w = dims[1], dims[2]
    return (h is None or h > 1) and (w is None or w > 1)


def _get_layer_output_shape(layer: Any) -> Any:
    """Ambil output shape layer secara aman di Keras 2 & Keras 3."""
    if hasattr(layer, "output"):
        try:
            return layer.output.shape
        except Exception:
            pass
    return getattr(layer, "output_shape", None)


def _find_last_spatial_layer(model: Any, *, allow_nested_models: bool = False) -> Any | None:
    """Cari layer spasial 4D terakhir (Conv2D atau aktivasi pasca-konvolusi seperti post_relu)."""
    import tensorflow as tf

    layers_list = list(getattr(model, "layers", []))
    last_conv = None
    last_act = None

    for layer in reversed(layers_list):
        if isinstance(layer, tf.keras.Model) and not allow_nested_models:
            continue
        cls_name = layer.__class__.__name__
        shape = _get_layer_output_shape(layer)
        if not _is_spatial_4d(shape):
            continue

        # Jika menemukan aktivasi (mis. post_relu ResNet50V2) sebelum conv terakhir,
        # simpan sebagai kandidat utama selama ada conv di belakangnya.
        if cls_name in _ACT_LAYER_NAMES and last_act is None and last_conv is None:
            last_act = layer
        elif cls_name in _CONV_LAYER_NAMES:
            last_conv = layer
            break

    if last_act is not None and last_conv is not None:
        # Pastikan tidak ada pooling/flatten di antara last_conv dan last_act
        conv_idx = layers_list.index(last_conv)
        act_idx = layers_list.index(last_act)
        between = layers_list[conv_idx + 1 : act_idx]
        if all("Pool" not in lyr.__class__.__name__ for lyr in between):
            return last_act

    if last_conv is not None:
        return last_conv

    # Fallback: cari layer 4D non-Input/non-Pooling terakhir
    for layer in reversed(layers_list):
        if isinstance(layer, tf.keras.Model) and not allow_nested_models:
            continue
        cls_name = layer.__class__.__name__
        if cls_name == "InputLayer" or "Pool" in cls_name:
            continue
        if _is_spatial_4d(_get_layer_output_shape(layer)):
            return layer

    return None


def _find_nested_cnn_backbone(model: Any) -> tuple[Any, Any] | None:
    """Cari sub-model CNN (seperti VGG16 / ResNet50V2) dan layer spasial target di dalamnya."""
    import tensorflow as tf

    for layer in reversed(getattr(model, "layers", [])):
        if isinstance(layer, tf.keras.Model):
            inner_target = _find_last_spatial_layer(layer, allow_nested_models=False)
            if inner_target is not None:
                return layer, inner_target
    return None


def _get_node_inputs(node: Any) -> list[Any]:
    """Ambil daftar symbolic input tensor dari node graf (kompatibel Keras 2 & 3)."""
    for attr in ("input_tensors", "inputs"):
        val = getattr(node, attr, None)
        if val:
            return list(val) if isinstance(val, (list, tuple)) else [val]
    return []


def _get_node_outputs(node: Any) -> list[Any]:
    """Ambil daftar symbolic output tensor dari node graf (kompatibel Keras 2 & 3)."""
    for attr in ("output_tensors", "outputs"):
        val = getattr(node, attr, None)
        if val:
            return list(val) if isinstance(val, (list, tuple)) else [val]
    return []


def _find_outer_node(parent_model: Any, target_layer: Any) -> Any | None:
    """Temukan node graf Functional pada parent_model yang memanggil target_layer."""
    nodes_by_depth = getattr(parent_model, "_nodes_by_depth", None)
    if isinstance(nodes_by_depth, dict):
        for depth in sorted(nodes_by_depth.keys()):
            for node in nodes_by_depth[depth]:
                if getattr(node, "operation", None) is target_layer:
                    return node
    inbound = getattr(target_layer, "_inbound_nodes", [])
    if inbound:
        return inbound[-1]
    return None


def _call_model_inputs(
    keras_model: Any,
    cnn_input: np.ndarray,
    glcm_scaled: np.ndarray,
) -> Any:
    """Susun input model (mendukung dict {'img_input', 'glcm_input'} maupun list)."""
    import tensorflow as tf

    img_t = tf.convert_to_tensor(cnn_input, dtype=tf.float32)
    glcm_t = tf.convert_to_tensor(glcm_scaled, dtype=tf.float32)

    if isinstance(keras_model.input, dict):
        return keras_model({"img_input": img_t, "glcm_input": glcm_t}, training=False)

    # Jika model menerima list input, cocokkan berdasarkan nama input
    input_names = [getattr(inp, "name", "") for inp in keras_model.inputs]
    if len(input_names) == 2:
        if "glcm" in input_names[0].lower():
            return keras_model([glcm_t, img_t], training=False)
        return keras_model([img_t, glcm_t], training=False)

    return keras_model({"img_input": img_t, "glcm_input": glcm_t}, training=False)


def _normalize_heatmap(conv_out: Any, grads: Any) -> np.ndarray:
    """Hitung peta Grad-CAM (Selvaraju et al., 2017) ternormalisasi ke [0, 1]."""
    import tensorflow as tf

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_out[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap)

    max_val = float(tf.reduce_max(heatmap))
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    return heatmap.numpy().astype(np.float32)


def compute_gradcam(
    model: Any,
    cnn_input: np.ndarray,
    glcm_scaled: np.ndarray,
    class_idx: int,
) -> tuple[np.ndarray, str]:
    """Hitung heatmap Grad-CAM 2D (nilai 0..1) untuk kelas target.

    Returns:
        (heatmap_2d, target_layer_name)

    Raises:
        ValueError: Jika model tidak memiliki layer konvolusi spasial 4D yang kompatibel.
    """
    import tensorflow as tf

    # Prioritas 1: layer Conv2D / aktivasi spasial langsung di top-level graf model
    top_layer = _find_last_spatial_layer(model, allow_nested_models=False)
    if top_layer is not None:
        node = _find_outer_node(model, top_layer)
        node_outs = _get_node_outputs(node) if node is not None else []
        target_out = node_outs[0] if node_outs else top_layer.output
        grad_model = tf.keras.Model(inputs=model.input, outputs=[target_out, model.output])

        with tf.GradientTape() as tape:
            conv_out, preds = _call_model_inputs(grad_model, cnn_input, glcm_scaled)
            if isinstance(preds, (list, tuple)):
                preds = preds[0]
            loss = preds[:, class_idx]

        grads = tape.gradient(loss, conv_out)
        if grads is None:
            raise ValueError(f"Gradien bernilai None pada layer '{top_layer.name}'.")
        return _normalize_heatmap(conv_out, grads), top_layer.name

    # Prioritas 2: backbone CNN nested (VGG16 / ResNet50V2 sebagai sub-model)
    nested = _find_nested_cnn_backbone(model)
    if nested is None:
        raise ValueError(
            "Tidak ditemukan layer konvolusi 4D yang kompatibel untuk Grad-CAM pada arsitektur model ini."
        )

    backbone, inner_target = nested
    node = _find_outer_node(model, backbone)
    node_ins = _get_node_inputs(node) if node is not None else []
    node_outs = _get_node_outputs(node) if node is not None else []
    if not node_ins or not node_outs:
        raise ValueError(
            f"Node graf untuk backbone '{backbone.name}' tidak dapat ditelusuri."
        )

    bb_in_sym = node_ins[0]
    bb_out_sym = node_outs[0]

    # Tahap A (outer tape): hitung d(score_c) / d(backbone_output)
    outer_gm = tf.keras.Model(
        inputs=model.input,
        outputs=[bb_in_sym, bb_out_sym, model.output],
    )
    with tf.GradientTape() as tape_outer:
        bb_in_val, bb_out_val, preds = _call_model_inputs(outer_gm, cnn_input, glcm_scaled)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        loss = preds[:, class_idx]

    dloss_dbb = tape_outer.gradient(loss, bb_out_val)
    if dloss_dbb is None:
        raise ValueError(f"Gradien outer bernilai None pada backbone '{backbone.name}'.")

    # Tahap B (inner tape): propagasi chain-rule VJP ke layer konvolusi terakhir di dalam backbone
    inner_gm = tf.keras.Model(
        inputs=backbone.input,
        outputs=[inner_target.output, backbone.output],
    )
    with tf.GradientTape() as tape_inner:
        conv_out, bb_out_inner = inner_gm(bb_in_val, training=False)
        surrogate = tf.reduce_sum(bb_out_inner * tf.stop_gradient(dloss_dbb))

    grads = tape_inner.gradient(surrogate, conv_out)
    if grads is None:
        raise ValueError(
            f"Gradien inner bernilai None pada layer '{backbone.name}/{inner_target.name}'."
        )

    return _normalize_heatmap(conv_out, grads), f"{backbone.name}/{inner_target.name}"


def create_gradcam_overlay(
    base_gray_or_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    colormap: int = DEFAULT_COLORMAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Buat citra overlay Grad-CAM (RGB uint8) dan citra heatmap murni (RGB uint8)."""
    if base_gray_or_rgb.ndim == 2:
        base_rgb = np.stack([base_gray_or_rgb] * 3, axis=-1)
    else:
        base_rgb = base_gray_or_rgb[:, :, :3]

    h, w = base_rgb.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)

    hm_u8 = np.uint8(np.round(hm_resized * 255.0))
    hm_bgr = cv2.applyColorMap(hm_u8, colormap)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)

    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    overlay = np.clip(
        (1.0 - alpha_clamped) * base_rgb.astype(np.float32) + alpha_clamped * hm_rgb.astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)
    return overlay, hm_rgb


def create_colorbar_strip(
    colormap: int = DEFAULT_COLORMAP,
    width: int = 320,
    height: int = 16,
) -> np.ndarray:
    """Buat strip legenda gradasi warna (0.0 -> 1.0) dalam format RGB uint8."""
    gradient = np.linspace(0, 255, width, dtype=np.uint8)[np.newaxis, :]
    strip_gray = np.repeat(gradient, height, axis=0)
    strip_bgr = cv2.applyColorMap(strip_gray, colormap)
    return cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB)


def summarize_gradcam_focus(heatmap: np.ndarray, high_threshold: float = 0.6) -> dict[str, Any]:
    """Hasilkan ringkasan tekstual area fokus Grad-CAM untuk aksesibilitas (WCAG 2.2 SC 1.1.1 & 1.4.1)."""
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    max_val = float(hm.max()) if hm.size > 0 else 0.0

    if max_val <= 1e-6:
        return {
            "has_focus": False,
            "high_area_pct": 0.0,
            "region_label": "tidak terdeteksi",
            "summary_text": (
                "Tidak terdapat area aktivasi positif yang dominan pada cabang CNN untuk kelas target ini."
            ),
        }

    high_mask = hm >= high_threshold
    high_area_pct = float(high_mask.mean() * 100.0)

    # Hitung pusat massa berbobot dari aktivasi tinggi (atau seluruh peta jika sempit)
    weights = np.where(high_mask, hm, 0.0)
    if float(weights.sum()) <= 1e-6:
        weights = hm
    rows, cols = np.indices(hm.shape)
    total_w = float(weights.sum())
    center_r = float((rows * weights).sum() / total_w) / max(hm.shape[0] - 1, 1)
    center_c = float((cols * weights).sum() / total_w) / max(hm.shape[1] - 1, 1)

    v_pos = "atas" if center_r < 1 / 3 else ("bawah" if center_r > 2 / 3 else "tengah")
    h_pos = "kiri" if center_c < 1 / 3 else ("kanan" if center_c > 2 / 3 else "tengah")

    if v_pos == "tengah" and h_pos == "tengah":
        region_label = "bagian tengah"
    elif v_pos == "tengah":
        region_label = f"sisi {h_pos}"
    elif h_pos == "tengah":
        region_label = f"bagian tengah-{v_pos}"
    else:
        region_label = f"kuadran {h_pos}-{v_pos}"

    summary_text = (
        f"Fokus aktivasi tertinggi cabang CNN berada di {region_label} citra "
        f"(cakupan aktivasi tinggi ≥{int(high_threshold * 100)}%: {high_area_pct:.1f}% area citra)."
    )
    return {
        "has_focus": True,
        "high_area_pct": high_area_pct,
        "region_label": region_label,
        "summary_text": summary_text,
    }
