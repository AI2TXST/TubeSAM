import cv2
import numpy as np
import torch

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def pred_mask(pred, box, logits, shape):
    box = np.asarray(box, dtype=np.float32)[None, :]
    with torch.inference_mode():
        m, score, _ = pred.predict(box=box, mask_input=logits, multimask_output=False)
    m = np.asarray(m)
    m = np.squeeze(m)
    if m.ndim != 2:
        raise RuntimeError(f"Unexpected mask shape {m.shape}")
    out = m > 0
    if out.shape != shape:
        out = cv2.resize(out.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return out


def model_load(name, device, bpe):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory: refusing CPU fallback")
    if name == "sam2":
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        pred = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large", device=device)
        params = next(pred.model.parameters())
        if params.device.type != "cuda":
            raise RuntimeError("SAM2 model on CPU")
        print(f"[MODEL] SAM2 model device={params.device} mask prompt=(256,256)", flush=True)
        return pred, (256, 256), None

    from sam3.model_builder import build_sam3_image_model
    main = build_sam3_image_model(
        bpe_path=bpe,
        device=device,
        eval_mode=True,
        checkpoint_path=None,
        load_from_HF=True,
        enable_inst_interactivity=True,
        enable_segmentation=True,
        compile=False,
    )
    pred = main.inst_interactive_predictor
    pm = pred.model
    for attr in ("backbone", "transformer", "input_geometry_encoder", "segmentation_head", "dot_prod_scoring"):
        if hasattr(pm, attr) and getattr(pm, attr) is None and hasattr(main, attr):
            setattr(pm, attr, getattr(main, attr))
    main.to(torch.device(device))
    pm.to(torch.device(device))
    sync()
    for label, m in [("main", main), ("tracker", pm), ("backbone", pm.backbone),
                     ("prompt", pm.sam_prompt_encoder), ("decoder", pm.sam_mask_decoder)]:
        devices = {str(p.device) for p in m.parameters()} | {str(b.device) for b in m.buffers()}
        print(f"[DEVICE] {label}: {devices}", flush=True)
        if not devices or any(not x.startswith("cuda") for x in devices):
            raise RuntimeError(f"{label} not on GPU: {devices}")
    sz = tuple(map(int, pm.sam_prompt_encoder.mask_input_size))
    pe_shape = tuple(pm.sam_prompt_encoder.get_dense_pe().shape[-2:])
    feat_shape = tuple(map(int, pred._bb_feat_sizes[-1]))
    if pe_shape != feat_shape:
        raise RuntimeError(f"Prompt geometry mismatch {pe_shape} vs {feat_shape}")
    with torch.inference_mode():
        dummy = torch.zeros((1, 1, *sz), dtype=torch.float32, device=pred.device)
        _, dense = pm.sam_prompt_encoder(points=None, boxes=None, masks=dummy)
    if tuple(dense.shape[-2:]) != pe_shape:
        raise RuntimeError("Prompt mask size incompatible")
    print(f"[MODEL] SAM3 mask prompt={sz}, embedding={feat_shape}", flush=True)
    return pred, sz, main
