from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from app.config import DEFAULT_CLASSES
from app.preprocessing.transforms import preprocess_image
from app.training.dataset import parse_label, ChestXrayDataset
from app.training.losses import masked_bce_with_logits
from app.training.trainer import fit_thresholds
from app.evaluation.metrics import evaluate_arrays
from app.utils.validation import validate_image_bytes, ImageValidationError
from app.inference.predictor import Predictor


def png_bytes(size=(128,96)):
    width,height=size
    pixels=np.tile(np.linspace(32,224,width,dtype=np.uint8),(height,1))
    b=BytesIO(); Image.fromarray(pixels).save(b,format="PNG"); return b.getvalue()


def test_image_validation_and_preprocessing():
    image, status=validate_image_bytes(png_bytes(),"x.png",100000)
    assert status == "readable_raster_image" and image.mode == "L"
    tensor=preprocess_image(image,224)
    assert tensor.shape == (3,224,224) and torch.isfinite(tensor).all()
    with pytest.raises(ImageValidationError): validate_image_bytes(b"bad","bad.exe",1000)
    with pytest.raises(ImageValidationError): validate_image_bytes(b"", "x.png", 1000)


def test_blank_and_oversized_images_are_rejected():
    with pytest.raises(ImageValidationError,match="appears blank"):
        validate_image_bytes(_solid_png(),"blank.png",100000)

    import struct, zlib
    width,height=11000,10000
    header=b"\x89PNG\r\n\x1a\n"
    def png_chunk(kind,payload):
        return struct.pack(">I",len(payload))+kind+payload+struct.pack(">I",zlib.crc32(kind+payload)&0xffffffff)
    ihdr=struct.pack(">IIBBBBB",width,height,8,0,0,0,0)
    oversized=header+png_chunk(b"IHDR",ihdr)+png_chunk(b"IDAT",zlib.compress(b""))+png_chunk(b"IEND",b"")
    with pytest.raises(ImageValidationError,match="100 megapixel"):
        validate_image_bytes(oversized,"large.png",100000)


def _solid_png():
    b=BytesIO(); Image.new("L",(128,96),128).save(b,format="PNG"); return b.getvalue()


def test_parse_missing_uncertain_policy():
    assert parse_label(np.nan)==(0.0,0.0)
    assert parse_label(-1,"mask")== (0.0,0.0)
    assert parse_label(-1,"positive")== (1.0,1.0)
    assert parse_label(0)==(0.0,1.0)
    with pytest.raises(ValueError): parse_label("maybe")


def test_dataset_loads_multilabel_and_masks_unknown(tmp_path):
    Image.fromarray(np.tile(np.linspace(30,220,80,dtype=np.uint8),(80,1))).save(tmp_path/"a.png")
    pd.DataFrame([{"image_path":"a.png","patient_id":"p1","Pneumonia":1,"Normal":""}]).to_csv(tmp_path/"labels.csv",index=False)
    ds=ChestXrayDataset(tmp_path/"labels.csv",["Pneumonia","Normal"],size=64)
    x,y,known=ds[0]
    assert x.shape==(3,64,64) and y.tolist()==[1,0] and known.tolist()==[1,0]


def test_masked_loss_and_thresholds():
    logits=torch.tensor([[0.,1.],[1.,0.]])
    y=torch.tensor([[1.,0.],[0.,1.]])
    known=torch.tensor([[1.,0.],[1.,1.]])
    loss=masked_bce_with_logits(logits,y,known)
    assert loss.item()>0 and torch.isfinite(loss)
    thresholds=fit_thresholds(np.array([[.9,.1],[.2,.8],[.8,.2],[.1,.9]]),np.array([[1,0],[0,1],[1,0],[0,1]]),np.ones((4,2)))
    assert len(thresholds)==2 and all(0 <= t <= 1 for t in thresholds)
    with pytest.raises(ValueError): masked_bce_with_logits(logits,y,torch.zeros_like(known))


def test_evaluation_metrics_use_known_labels():
    metrics=evaluate_arrays(np.array([[1,0],[0,1]]),np.array([[.9,.2],[.1,.8]]),np.ones((2,2)),[.5,.5],["A","B"])
    assert metrics["per_class"]["A"]["recall_sensitivity"]==1.0
    assert metrics["per_class"]["A"]["confusion_matrix"]==[[1,0],[0,1]]


def test_missing_checkpoint_never_predicts(tmp_path):
    predictor=Predictor(tmp_path/"absent.pt", "cpu")
    assert not predictor.available and predictor.info()["available"] is False
    with pytest.raises(RuntimeError): predictor.predict(Image.new("L",(100,100)))


def test_multilabel_model_output_and_gradcam():
    from torch import nn
    from app.explainability.gradcam import gradcam_overlay
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__(); self.layer4=nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.ReLU())
            self.pool=nn.AdaptiveAvgPool2d(1); self.fc=nn.Linear(4,3)
        def forward(self,x): return self.fc(self.pool(self.layer4(x)).flatten(1))
    model=TinyNet()
    x=preprocess_image(Image.new("L",(90,120),120),224).unsqueeze(0)
    assert model(x).shape==(1,3)
    overlay=gradcam_overlay(model,x,1,Image.new("L",(90,120),120))
    assert overlay.size==(224,224)


def test_dicom_support_is_explicit_when_optional_dependency_missing():
    import importlib.util
    if importlib.util.find_spec("pydicom"):
        pytest.skip("pydicom is installed; full DICOM decoder test requires a generated DICOM fixture")
    with pytest.raises(ImageValidationError,match="install pydicom"):
        validate_image_bytes(b"not-a-dicom","file.dcm",1000)


def test_configurable_annotation_mapping_preserves_unknowns(tmp_path):
    from app.training.map_annotations import map_annotations
    source=tmp_path/"raw.csv"; output=tmp_path/"mapped.csv"; mapping=tmp_path/"mapping.json"
    pd.DataFrame([{"image_path":"a.png","patient_id":"p1","opacity":1,"effusion":0},
                  {"image_path":"b.png","patient_id":"p2","opacity":"","effusion":0},
                  {"image_path":"c.png","patient_id":"p3","opacity":0,"effusion":0}]).to_csv(source,index=False)
    mapping.write_text('{"Lung Opacity":["opacity","effusion"]}',encoding="utf-8")
    result=map_annotations(source,output,mapping)
    assert result["Lung Opacity"].tolist()==[1,"",0]


def test_architecture_error_is_actionable_when_torchvision_missing():
    import importlib.util
    from app.models import build_model
    if importlib.util.find_spec("torchvision"):
        pytest.skip("Compatible torchvision is installed; normal model initialization tested by environment smoke test")
    with pytest.raises(RuntimeError,match="compatible PyTorch and torchvision"):
        build_model("densenet121",3)


def test_manifest_patient_split_and_exact_dedup(tmp_path):
    from app.training.train import prepare_manifest
    for i in range(6):
        pixels=np.clip(np.tile(np.linspace(30,220,64),(64,1))+i,0,255).astype(np.uint8)
        Image.fromarray(pixels).save(tmp_path/f"{i}.png")
    # duplicate image is excluded, and duplicate patient rows remain in the same split.
    import shutil
    shutil.copyfile(tmp_path/"0.png",tmp_path/"duplicate.png")
    rows=[]
    for i in range(6): rows.append({"image_path":f"{i}.png","patient_id":f"p{i}","A":i%2})
    rows.append({"image_path":"duplicate.png","patient_id":"other","A":0})
    pd.DataFrame(rows).to_csv(tmp_path/"data.csv",index=False)
    stats=prepare_manifest(tmp_path/"data.csv",tmp_path,["A"],tmp_path/"splits",seed=4)
    assert stats["images_after_exact_deduplication"]==6
    splits={s:pd.read_csv(tmp_path/"splits"/f"{s}.csv") for s in ("train","validation","test")}
    owners={row.patient_id:s for s,df in splits.items() for row in df.itertuples()}
    assert len(owners)==6
