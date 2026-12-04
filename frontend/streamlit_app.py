"""Streamlit research dashboard. Predictions and metrics are fetched from the API only."""
from __future__ import annotations
import io, json, os
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from app.config import _load_env_file

_load_env_file()

API = os.getenv("API_BASE_URL", os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")
CLASS_HELP = {
    "Pneumonia": "A lung infection that may be assessed with chest imaging.",
    "Tuberculosis": "An infectious disease caused by bacteria that most often affects the lungs.",
    "Cardiomegaly": "An enlarged heart appearance on imaging; this finding alone does not identify its cause.",
    "Pleural Effusion": "Excess fluid in the space between the lung lining and chest wall.",
    "Atelectasis": "Partial or complete collapse of lung tissue, often with loss of lung volume.",
    "Lung Opacity": "A descriptive imaging finding for an area that appears more opaque; it is not a specific diagnosis.",
    "Edema": "For this label, fluid buildup in the lungs (pulmonary edema).",
    "Consolidation": "An imaging pattern of increased lung density that can occur with different processes.",
    "Pneumothorax": "Air in the space between the lung and chest wall, which can cause part of a lung to collapse.",
    "Normal": "The model's normal label; it does not rule out disease or other findings.",
}
st.set_page_config(page_title="Chest X-ray AI Research", page_icon="🩻", layout="wide")
st.markdown("""
<style>
.stApp {background: linear-gradient(120deg,#f5f9ff,#ffffff 55%); color:#10243a}
[data-testid="stSidebar"] {background:#0b1f36;color:white}
.hero {padding:1.4rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#102b4e,#145a88);color:white;margin:.4rem 0 1.2rem}
.notice {padding:1rem;border-left:5px solid #e0a52b;background:#fff7df;border-radius:8px;color:#513b08}
.metric {border:1px solid #d7e4f2;border-radius:14px;padding:1rem;background:white}
</style>
""", unsafe_allow_html=True)
st.sidebar.title("🩻 CXR Research")
page = st.sidebar.radio("Navigation", ["Home Dashboard", "X-ray Analysis", "Prediction Results", "Model Performance", "Training Center", "About the Model"])
st.sidebar.markdown("<div class='notice'>Research and education only. Not a medical diagnosis.</div>", unsafe_allow_html=True)

def get_json(route):
    try:
        response = requests.get(f"{API}{route}", timeout=2); response.raise_for_status(); return response.json()
    except requests.RequestException as exc:
        st.error(f"API unavailable at {API}. Start the FastAPI server. Details: {exc}")
        return None

if "result" not in st.session_state: st.session_state.result = None
if "upload_bytes" not in st.session_state: st.session_state.upload_bytes = None
if "heatmap_refs" not in st.session_state: st.session_state.heatmap_refs = []

if page == "Home Dashboard":
    st.markdown("<div class='hero'><h1>Chest X-ray Multi-Disease Research</h1><p>Patient-level training, multi-label probabilities, and explainability with real checkpoints.</p></div>", unsafe_allow_html=True)
    info = get_json("/model-info")
    a,b,c=st.columns(3)
    a.metric("Model available", "Yes" if info and info.get("available") else "No trained checkpoint")
    b.metric("Architecture", info.get("model_name","—") if info else "—")
    c.metric("Supported labels", len(info.get("supported_classes",[])) if info else 0)
    if info and info.get("available"):
        summary=info.get("training_info",{}).get("dataset_summary",{})
        if summary:
            st.subheader("Training dataset summary")
            st.json(summary)
    st.subheader("Workflow")
    st.write("Upload an image, obtain independent class scores from a trained model, and inspect Grad-CAM visualizations for selected outputs.")
    st.info("Image decoding checks file integrity and dimensions. They do not verify that an image is a chest X-ray. Use only appropriate, de-identified data you are authorized to process.")
    st.subheader("Supported conditions")
    supported=info.get("supported_classes",[]) if info and info.get("available") else list(CLASS_HELP)
    st.write(", ".join(supported) if info and info.get("available") else "Candidate labels: configure only the conditions present in your dataset.")
    with st.expander("What these label names mean"):
        st.caption("Brief glossary only. Labels and scores are model outputs, not findings confirmed by a clinician.")
        for name in supported:
            if name in CLASS_HELP: st.markdown(f"**{name}:** {CLASS_HELP[name]}")
    st.caption("No model performance or predictions are shown until real training and held-out evaluation artifacts have been saved.")

elif page == "X-ray Analysis":
    st.markdown("<div class='hero'><h1>X-ray Analysis</h1><p>Upload an authorized JPG, PNG, or optional DICOM file.</p></div>", unsafe_allow_html=True)
    upload=st.file_uploader("Chest X-ray image", type=["jpg","jpeg","png","dcm","dicom"])
    if upload:
        data=upload.getvalue(); st.session_state.upload_bytes=data
        try:
            image=Image.open(io.BytesIO(data)); st.image(image, caption=f"Uploaded image • {image.width} × {image.height}", width=500)
            st.success("Readable image file. This check does not confirm that the content is a chest X-ray.")
        except Exception as exc: st.error(f"Unable to preview the image: {exc}")
        info=get_json("/model-info")
        if not info or not info.get("available"):
            st.warning("Prediction is unavailable because no trained checkpoint is installed. Follow the training steps in README.md.")
        elif st.button("Analyze image", type="primary"):
            with st.spinner("Running model inference…"):
                try:
                    resp=requests.post(f"{API}/predict", files={"file":(upload.name,data,upload.type or "application/octet-stream")}, timeout=120)
                    if resp.ok:
                        st.session_state.result=resp.json(); st.session_state.upload_name=upload.name
                        st.session_state.heatmap_refs=[]
                        st.success("Analysis completed. Review the uncertainty and medical disclaimer.")
                    else: st.error(f"API returned {resp.status_code}: {resp.text}")
                except requests.RequestException as exc: st.error(f"Prediction request failed: {exc}")
    if st.session_state.result:
        st.info("Results are available on the Prediction Results page.")

elif page == "Prediction Results":
    st.markdown("<div class='hero'><h1>Prediction Results</h1><p>Independent multi-label scores and model decision thresholds.</p></div>", unsafe_allow_html=True)
    result=st.session_state.result
    if not result: st.info("Analyze an image first.")
    else:
        status=result["overall_status"].upper()
        (st.error if status=="ABNORMAL" else st.warning if status=="UNCERTAIN" else st.success)(f"Overall model status: {status}")
        if result.get("uncertainty_note"): st.warning(result["uncertainty_note"])
        st.caption(f"Image ID: {result['image_id']} · Model: {result['model_name']} {result['model_version']} · File check: {result['image_validation']}")
        rows=result["predictions"]
        df=pd.DataFrame([{**r,"probability_percent":round(100*r["probability"],2)} for r in rows])
        st.dataframe(df[["disease","probability_percent","threshold","classification"]], use_container_width=True, hide_index=True)
        st.bar_chart(df.set_index("disease")["probability"])
        with st.expander("About the supported labels"):
            st.caption("These short definitions explain the label vocabulary only; they do not interpret this image.")
            for row in rows:
                if row["disease"] in CLASS_HELP: st.markdown(f"**{row['disease']}:** {CLASS_HELP[row['disease']]}")
        st.caption(f"Generated: {result.get('prediction_timestamp','unknown')}")
        selected=st.multiselect("Generate Grad-CAM for classes", [r["disease"] for r in rows], default=result.get("gradcam_classes",[]))
        original_col,heatmap_col=st.columns(2)
        if st.session_state.upload_bytes:
            with original_col:
                st.image(Image.open(io.BytesIO(st.session_state.upload_bytes)),caption="Original uploaded image")
        with heatmap_col:
            if st.button("Generate selected Grad-CAMs") and st.session_state.upload_bytes:
                for disease in selected:
                    try:
                        resp=requests.post(f"{API}/explain", params={"disease":disease}, files={"file":(st.session_state.get("upload_name","image.png"),st.session_state.upload_bytes,"application/octet-stream")}, timeout=120)
                        if resp.ok:
                            reference=resp.headers.get("X-Heatmap-Reference")
                            if reference and reference not in st.session_state.heatmap_refs: st.session_state.heatmap_refs.append(reference)
                            st.image(resp.content, caption=f"{disease} Grad-CAM. Attention is not proof of disease.")
                            st.download_button(f"Download {disease} heatmap", resp.content, file_name=f"gradcam_{disease.lower().replace(' ','_')}.png", mime="image/png", key=f"download_{disease}")
                        else: st.error(resp.text)
                    except requests.RequestException as exc: st.error(f"Could not generate Grad-CAM: {exc}")
        report={**result,"gradcam_image_references":st.session_state.heatmap_refs,"model_limitations":["Research output; not clinically validated.","Grad-CAM is not proof of disease."],"medical_disclaimer":"AI research output. Not a medical diagnosis."}
        st.download_button("Download prediction report (JSON)", json.dumps(report,indent=2), file_name="prediction_report.json", mime="application/json")
        st.markdown("<div class='notice'><b>Research use only.</b> Grad-CAM is a model sensitivity visualization, not proof that a condition exists in a highlighted region.</div>", unsafe_allow_html=True)

elif page == "Model Performance":
    st.markdown("<div class='hero'><h1>Model Performance</h1><p>Metrics are loaded from saved independent test-set evaluation.</p></div>", unsafe_allow_html=True)
    data=get_json("/evaluation")
    if data and not data.get("available"): st.info(data.get("message"))
    elif data:
        metrics=data["metrics"]
        st.caption(f"Evaluation split: {data.get('split','not specified')} · Accuracy may be misleading with class imbalance.")
        macro=metrics.get("macro",{})
        m1,m2,m3,m4,m5=st.columns(5)
        m1.metric("Macro ROC-AUC",f"{macro.get('roc_auc'):.3f}" if macro.get("roc_auc") is not None else "—")
        m2.metric("Macro precision",f"{macro.get('precision'):.3f}" if macro.get("precision") is not None else "—")
        m3.metric("Macro recall",f"{macro.get('recall_sensitivity'):.3f}" if macro.get("recall_sensitivity") is not None else "—")
        m4.metric("Macro specificity",f"{macro.get('specificity'):.3f}" if macro.get("specificity") is not None else "—")
        m5.metric("Macro F1",f"{macro.get('f1'):.3f}" if macro.get("f1") is not None else "—")
        per_class=pd.DataFrame(metrics.get("per_class",{})).T
        st.dataframe(per_class, use_container_width=True)
        if not per_class.empty:
            charts=per_class[[c for c in ("recall_sensitivity","specificity","f1") if c in per_class.columns]]
            if not charts.empty: st.bar_chart(charts)
        st.subheader("Macro and micro summaries")
        st.json({"macro":metrics.get("macro"),"micro":metrics.get("micro")})
        st.caption(metrics.get("accuracy_note",""))
        for filename in ["training_history.png"]+[f"{kind}_{i}.png" for i in range(20) for kind in ("roc","pr","cm")]:
            try:
                plot=requests.get(f"{API}/evaluation/plots/{filename}",timeout=5)
                if plot.ok: st.image(plot.content,caption=filename.replace("_"," "))
            except requests.RequestException: break
        comparison=os.path.abspath(os.path.join(os.path.dirname(__file__),"..","artifacts","model_comparison.csv"))
        if os.path.isfile(comparison):
            st.subheader("Measured architecture comparison")
            st.dataframe(pd.read_csv(comparison),use_container_width=True)

elif page == "Training Center":
    st.markdown("<div class='hero'><h1>Training Center</h1><p>Start a bounded training run from data under the project datasets folder.</p></div>", unsafe_allow_html=True)
    status=get_json("/training-status")
    if status:
        st.metric("Training status",status.get("state","unknown"))
        if status.get("total_epochs"): st.progress(min(1.0,status.get("epoch",0)/status["total_epochs"]),text=f"Epoch {status.get('epoch',0)} / {status['total_epochs']}")
        if status.get("logs"): st.code("\n".join(status["logs"][-30:]))
    with st.form("training_form"):
        st.caption("CSV and image folder must be inside the project datasets directory. The backend never accepts shell commands or arbitrary output paths.")
        csv_path=st.text_input("Canonical annotations CSV","datasets/canonical.csv")
        image_root=st.text_input("Image folder","datasets/images")
        class_text=st.text_input("Actual label columns, comma separated","Pneumonia, Pleural Effusion")
        model_name=st.selectbox("Architecture",["densenet121","resnet50","efficientnet_b0"])
        c1,c2,c3=st.columns(3); epochs=c1.number_input("Epochs",min_value=1,max_value=200,value=20); batch=c2.number_input("Batch size",min_value=1,max_value=128,value=16); size=c3.selectbox("Image size",[224,320,384],index=0)
        loss=st.selectbox("Loss",["bce","focal"]); uncertain=st.selectbox("Uncertain labels",["mask","negative","positive"])
        pretrained=st.checkbox("Use torchvision pretrained weights",value=False)
        start=st.form_submit_button("Start training",type="primary")
    if start:
        payload={"csv_path":csv_path,"image_root":image_root,"classes":[c.strip() for c in class_text.split(",") if c.strip()],"model":model_name,"epochs":int(epochs),"batch_size":int(batch),"image_size":size,"loss":loss,"uncertain_policy":uncertain,"pretrained":pretrained}
        try:
            token=os.getenv("TRAINING_API_TOKEN","")
            response=requests.post(f"{API}/training/start",json=payload,headers={"X-Training-Token":token} if token else {},timeout=20)
            if response.status_code==202:
                st.session_state.training_started=True
                st.success(f"Training started. Job ID: {response.json()['job_id']}")
                st.rerun()
            else: st.error(f"Training was not started ({response.status_code}): {response.text}")
        except requests.RequestException as exc: st.error(f"Could not start training: {exc}")
    if st.button("Refresh training status"): st.rerun()
    if status and status.get("state")=="running":
        if st.button("Stop training"):
            try:
                token=os.getenv("TRAINING_API_TOKEN","")
                response=requests.post(f"{API}/training/stop",headers={"X-Training-Token":token} if token else {},timeout=10)
                st.info(response.text if response.ok else f"{response.status_code}: {response.text}")
            except requests.RequestException as exc: st.error(f"Could not stop training: {exc}")

else:
    st.markdown("<div class='hero'><h1>About the Model</h1><p>Architecture and training metadata from the installed checkpoint.</p></div>", unsafe_allow_html=True)
    info=get_json("/model-info")
    if info:
        st.json(info)
        st.subheader("Method")
        st.write("Multi-label sigmoid scores with per-class thresholds selected on the validation set. The test split is held out from training and threshold selection. Missing labels are masked unless a policy is explicitly configured.")
        st.write("Architectures: DenseNet121, ResNet50, EfficientNet-B0. Transfer learning is optional. Training and inference are separate.")
        st.write("Dataset sources: NIH ChestX-ray14, CheXpert, MIMIC-CXR, or other datasets only when access terms and licensing allow. The project does not download gated datasets or bypass registration.")
        st.markdown("Label glossary references: [MedlinePlus: pneumonia](https://medlineplus.gov/pneumonia.html), [WHO: tuberculosis](https://www.who.int/news-room/fact-sheets/detail/tuberculosis), [Mayo Clinic: cardiomegaly](https://www.mayoclinic.org/diseases-conditions/enlarged-heart/symptoms-causes/syc-20355436), [MedlinePlus: pleural effusion](https://medlineplus.gov/ency/article/000086.htm), [Merck Manual: atelectasis](https://www.merckmanuals.com/professional/pulmonary-disorders/bronchiectasis-and-atelectasis/atelectasis), [NHLBI: atelectasis, pulmonary edema, and pneumothorax](https://www.nhlbi.nih.gov/health/ventilator/risks).")
        st.markdown("<div class='notice'><b>Limitations:</b> Research software, not clinically validated. Image readability checks do not establish modality or anatomical suitability. Performance depends on data quality, label policy, population, and acquisition domain.</div>", unsafe_allow_html=True)
