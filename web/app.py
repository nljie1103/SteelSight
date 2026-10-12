"""SteelSight - local Streamlit interface for teacher's Project 5 NEU-CLS model."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from steel_core import CLASS_DETAILS, gradcam_heatmap, load_model_bundle, open_safe_image, predict

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT.parent / "trained_models"  # web 上一级：项目5/trained_models
MODEL_PATH = MODEL_DIR / "steel_resnet18_best.pth"
CONFIG_PATH = MODEL_DIR / "steel_resnet18_config.json"
ALLOWED_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
MAX_BATCH = 30

st.set_page_config(
    page_title="SteelSight · 钢材表面缺陷智能识别",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { --steel-navy:#16253d; --steel-blue:#2563eb; --steel-muted:#64748b; }
.stApp { background: linear-gradient(160deg,#f7faff 0%,#f5f8fc 52%,#eff5fa 100%); }
.block-container { max-width:1260px; padding-top:1.8rem; padding-bottom:4rem; }
[data-testid="stSidebar"] { background:#f1f6fc; border-right:1px solid #dce6f3; }
[data-testid="stSidebar"] .stMarkdown p { color:#465773; }
h1,h2,h3 { color:#172944 !important; letter-spacing:-.025em; }
h1 { font-weight:760 !important; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {
 background:linear-gradient(110deg,#2563eb,#147eb9); border:0; box-shadow:0 5px 16px #2563eb2e;
 border-radius:10px; font-weight:650; min-height:2.8rem;
}
.stButton button, .stDownloadButton button {border-radius:10px;}
[data-testid="stMetric"] {padding:16px; border:1px solid #e0eaf4; background:#fff; border-radius:15px; box-shadow:0 4px 18px #23375b08;}
[data-testid="stFileUploader"] {border-radius:14px; overflow:hidden;}
[data-testid="stAlert"] {border-radius:12px;}
[data-testid="stExpander"] {border:1px solid #dae7f3; border-radius:12px; background:#fff;}
.hero { background:linear-gradient(115deg,#0e2445,#17365b 60%,#215d83); padding:30px 34px; border-radius:20px;
 color:white; margin-bottom:25px; position:relative; overflow:hidden; box-shadow:0 15px 30px #142b4830; }
.hero::after { content:''; position:absolute; width:240px;height:240px; border:1px solid #ffffff33;
 border-radius:50%; right:-45px;top:-95px; box-shadow:0 0 0 45px #ffffff09,0 0 0 95px #ffffff06; }
.hero-top {font-size:12px;color:#aee2fc;letter-spacing:.22em;font-weight:700;margin-bottom:10px;}
.hero-title {font-size:clamp(25px,2.7vw,36px);font-weight:780;line-height:1.3;letter-spacing:-.04em;}
.hero-sub {font-size:14px; color:#c5d9ee;margin-top:11px; max-width:660px;line-height:1.8;}
.hero-pill {display:inline-block; background:#ffffff17; border:1px solid #ffffff33; border-radius:30px;
 padding:6px 11px; margin-top:16px; font-size:12px;color:#e4f6ff;}
.eyebrow {color:#1d70bb;font-weight:750;font-size:12px;letter-spacing:.12em;margin-bottom:5px;}
.result-panel {background:linear-gradient(140deg,#e9f6fa,#eaf2ff); border:1px solid #cde2f2;
 border-radius:17px; padding:22px 24px;margin-bottom:14px;}
.result-overline {color:#43617c;font-size:13px; font-weight:600;}
.result-title {font-size:28px;font-weight:760;color:#12324e;margin:5px 0;}
.result-sub {font-size:13px;color:#536981;}
.small-note {font-size:12px;color:#697e94;line-height:1.7;}
.section-gap {height:12px;}
.status-line {padding:11px 12px;border-radius:10px;background:#e4f3ee;color:#16755a;font-size:13px;font-weight:650;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载 ResNet18 模型，请稍候…")
def get_bundle(model_path: str, mtime_ns: int, config_path: str, config_mtime_ns: int):
    # mtime parameters invalidate cache if training output changes on disk.
    return load_model_bundle(Path(model_path), Path(config_path))


@st.cache_data(show_spinner=False, max_entries=180)
def cached_predict(content: bytes, model_path: str, model_stamp: int, config_stamp: int):
    model = get_bundle(model_path, model_stamp, str(CONFIG_PATH), config_stamp)
    return predict(content, model)


@st.cache_data(show_spinner=False, max_entries=18)
def cached_heatmap(content: bytes, model_path: str, model_stamp: int, config_stamp: int):
    model = get_bundle(model_path, model_stamp, str(CONFIG_PATH), config_stamp)
    return gradcam_heatmap(content, model)


def read_uploaded(uploaded):
    # Streamlit stores uploads in memory; no disk persistence of user images.
    data = uploaded.getvalue()
    image = open_safe_image(data)
    return data, image


def format_display(code: str) -> str:
    info = CLASS_DETAILS[code]
    return f"{info['zh']} · {info['en']}"


def prediction_rows(result: dict):
    return sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True)


def result_record(filename: str, result: dict) -> dict:
    record = {
        "文件名称": filename,
        "预测代码": result["code"],
        "预测类别": result["name"],
        "英文类别": result["en"],
        "预测概率(%)": round(result["confidence"] * 100, 2),
        "图片宽度(px)": result["image_size"][0],
        "图片高度(px)": result["image_size"][1],
        "推理耗时(ms)": round(result["inference_ms"], 1),
    }
    for code, p in result["probabilities"].items():
        record[f"{code}概率(%)"] = round(p * 100, 2)
    return record


def info_probabilities(result: dict):
    st.markdown("#### 六类缺陷预测概率")
    for code, p in prediction_rows(result):
        a, b, c = st.columns([2.3, 5.8, 1.3], gap="small", vertical_alignment="center")
        with a:
            st.caption(f"{CLASS_DETAILS[code]['zh']}  ({code})")
        with b:
            st.progress(float(p))
        with c:
            st.write(f"**{p:.1%}**")


def section_header(en: str, title: str, intro: str):
    st.markdown(f'<div class="eyebrow">{en}</div>', unsafe_allow_html=True)
    st.subheader(title)
    st.caption(intro)


st.markdown("""
<div class="hero">
 <div class="hero-top">STEELSIGHT / NEU SURFACE DEFECT DATABASE</div>
 <div class="hero-title">钢材表面缺陷 · 智能视觉检测平台</div>
 <div class="hero-sub">基于 PyTorch ResNet18 的工业表面图像六分类。支持单图识别、批量检测、预测概率分析与本地报告导出。</div>
 <div class="hero-pill">● 本地 CPU 推理　 ·　 图片不上传云端　 ·　 项目 5 / Streamlit</div>
</div>
""", unsafe_allow_html=True)

model_ready = MODEL_PATH.is_file()
model_stamp = MODEL_PATH.stat().st_mtime_ns if model_ready else 0
config_stamp = CONFIG_PATH.stat().st_mtime_ns if CONFIG_PATH.is_file() else 0

with st.sidebar:
    st.markdown("### ◈ SteelSight")
    st.caption("本地视觉智能检测工作站")
    st.divider()
    page = st.radio("选择功能", ["🔎 单张检测", "▦ 批量检测", "📈 模型分析"], label_visibility="collapsed")
    st.divider()
    st.markdown("**运行环境**")
    if model_ready:
        st.markdown('<div class="status-line">● 模型权重已发现</div>', unsafe_allow_html=True)
    else:
        st.error("模型权重缺失")
    st.caption("运行模式：CPU · 完全离线")
    st.caption("模型：ResNet18 / 六分类")
    st.divider()
    st.markdown("**使用说明**")
    st.caption("1. 上传钢材表面图像。\n\n2. 点击开始检测。\n\n3. 查看分类结果和概率。\n\n4. 按需导出检测报告。")
    st.caption("📍 课堂实验项目 · 非生产质量检验认证系统")

if not model_ready:
    st.error("还没有找到训练好的模型文件，无法进行识别。")
    st.code(str(MODEL_PATH), language=None)
    st.info("模型应位于 web 上一级（项目5根目录）的 trained_models 文件夹中，不需要复制进 web。确认文件存在后刷新本页。")
    st.stop()

try:
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    bundle = get_bundle(str(MODEL_PATH), model_stamp, str(CONFIG_PATH), config_stamp)
except Exception as exc:
    st.error("模型加载失败，请确认你使用的是上一阶段训练脚本导出的权重文件。")
    st.exception(exc)
    st.stop()

if page.startswith("🔎"):
    section_header("SINGLE IMAGE INSPECTION", "单张图片检测", "上传热轧钢材表面图片，模型将预测六种缺陷类型中的一种。")
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        upload = st.file_uploader("上传钢材缺陷图片", type=ALLOWED_TYPES, accept_multiple_files=False, key="single_upload", help="PNG / JPG / BMP / WebP；最大 20 MB")
        show_heatmap = st.checkbox("识别后生成 Grad-CAM 关注热力图（CPU 可能稍慢）", value=False, key="heatmap_toggle")
        if upload is not None:
            try:
                contents, image = read_uploaded(upload)
                st.image(image, caption=f"{upload.name} · {image.width}×{image.height}", use_container_width=True)
                st.caption(f"大小：{len(contents)/1024:.1f} KB · 图像仅在本机内存中处理")
            except ValueError as exc:
                contents = None
                st.error(str(exc))
        else:
            contents = None
            st.info("可以使用老师 NEU-CLS 数据集中的 BMP 图片测试，例如 Sc_1.bmp。")
        clicked = st.button("✦ 开始智能识别", type="primary", use_container_width=True, disabled=contents is None)
        if clicked and contents is not None:
            with st.spinner("模型正在分析图像…"):
                try:
                    result = cached_predict(contents, str(MODEL_PATH), model_stamp, config_stamp)
                    digest = hashlib.sha256(contents).hexdigest()
                    st.session_state.single_result = {"digest": digest, "model_stamp": model_stamp, "result": result}
                except Exception as exc:
                    st.error(f"识别失败：{exc}")
    with right:
        current = st.session_state.get("single_result")
        if contents is not None and current and current["digest"] == hashlib.sha256(contents).hexdigest() and current["model_stamp"] == model_stamp:
            result = current["result"]
            st.markdown(f'''<div class="result-panel">
               <div class="result-overline">AI 检测结果 / PREDICTION</div>
               <div class="result-title">{result["name"]} <span style="font-size:16px;color:#4a6c89;">{result["code"]}</span></div>
               <div class="result-sub">{result["en"]} · 模型预测概率：<b>{result["confidence"]:.2%}</b></div>
               </div>''', unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("预测概率", f"{result['confidence']:.2%}")
            m2.metric("推理耗时", f"{result['inference_ms']:.0f} ms")
            if result["confidence"] < .75:
                st.warning("预测分布较分散，请结合原图复核。75% 是演示用提醒阈值，不是校准后的可靠性界限。")
            else:
                st.caption("预测概率来自 Softmax，并不等于真实正确率。对非钢材或数据集外图片也可能给出很高的概率。")
            info_probabilities(result)
            details = CLASS_DETAILS[result["code"]]
            st.info("**缺陷说明：**" + details["description"])
            st.download_button(
                "↓ 下载本次识别结果（JSON）",
                data=json.dumps({"文件": upload.name, **result_record(upload.name, result)}, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="steel_inspection_result.json", mime="application/json", use_container_width=True,
            )
        else:
            st.markdown("#### 等待分析")
            st.caption("上传图片并点击「开始智能识别」后，这里会显示预测结果、六类概率及识别用时。")
            st.markdown("""
            <div style="background:#fff;border:1px dashed #cbd9e8;border-radius:16px;
                        padding:36px;text-align:center;color:#7391aa;">
              <div style="font-size:36px;margin-bottom:10px;">◎</div>
              <b style="color:#49647f;">准备就绪</b><br><span style="font-size:13px;">ResNet18 · 224 × 224 · Grayscale</span>
            </div>""", unsafe_allow_html=True)

    if contents is not None and current and current["digest"] == hashlib.sha256(contents).hexdigest() and current["model_stamp"] == model_stamp and show_heatmap:
        st.divider()
        section_header("EXPLAINABILITY", "模型关注区域可视化", "Grad-CAM 只反映模型对预测结果关注的图像区域，不等于精确缺陷定位。")
        with st.spinner("正在计算热力图…"):
            try:
                overlay = cached_heatmap(contents, str(MODEL_PATH), model_stamp, config_stamp)
                c1, c2 = st.columns(2)
                with c1:
                    st.image(image, caption="原始上传图片", use_container_width=True)
                with c2:
                    st.image(overlay, caption="Grad-CAM 关注热力图", use_container_width=True)
                st.download_button("下载热力图 PNG", data=overlay, file_name="steel_gradcam.png", mime="image/png")
            except Exception as exc:
                st.warning(f"无法生成热力图：{exc}")

elif page.startswith("▦"):
    section_header("BATCH INSPECTION", "批量缺陷检测", f"一次最多 {MAX_BATCH} 张图片，自动生成统计表格和可下载报告。")
    uploads = st.file_uploader("选择多张钢材图片", type=ALLOWED_TYPES, accept_multiple_files=True, key="batch_upload")
    if uploads:
        st.caption(f"已选择 {len(uploads)} 张图片。上传的文件仅在本地 Streamlit 服务器内处理。")
    if uploads and len(uploads) > MAX_BATCH:
        st.warning(f"一次最多上传 {MAX_BATCH} 张，请减少选择数量后重试。")
    eligible = uploads and 0 < len(uploads) <= MAX_BATCH
    if st.button("✦ 开始批量检测", type="primary", disabled=not eligible):
        rows = []
        failures = []
        progress = st.progress(0, text="准备开始...")
        for idx, item in enumerate(uploads):
            try:
                content, _ = read_uploaded(item)
                result = cached_predict(content, str(MODEL_PATH), model_stamp, config_stamp)
                rows.append(result_record(item.name, result))
            except Exception as exc:
                failures.append({"文件": item.name, "错误": str(exc)})
            progress.progress((idx + 1) / len(uploads), text=f"分析进度：{idx+1}/{len(uploads)}")
        progress.empty()
        st.session_state.batch_result = {
            "key": [(x.name, hashlib.sha256(x.getvalue()).hexdigest()) for x in uploads],
            "model_stamp": model_stamp,
            "rows": rows,
            "failures": failures,
        }
    current = st.session_state.get("batch_result")
    current_key = [(x.name, hashlib.sha256(x.getvalue()).hexdigest()) for x in uploads] if uploads and len(uploads) <= MAX_BATCH else None
    if current and current_key is not None and current["key"] == current_key and current["model_stamp"] == model_stamp:
        rows = current["rows"]
        failures = current["failures"]
        if rows:
            table = pd.DataFrame(rows)
            counts = table["预测类别"].value_counts()
            a,b,c = st.columns(3)
            a.metric("识别成功", f"{len(rows)} 张")
            b.metric("涉及缺陷类型", f"{len(counts)} 类")
            c.metric("平均最高预测概率", f"{table['预测概率(%)'].mean():.1f}%")
            st.markdown("#### 检测结果明细")
            st.dataframe(table, use_container_width=True, hide_index=True)
            left,right = st.columns([1,1], gap="large")
            with left:
                st.markdown("#### 类别分布")
                st.bar_chart(counts.rename_axis("缺陷类型").rename("图片数量"), horizontal=True)
            with right:
                st.markdown("#### 文件汇总")
                st.caption("本次检测结果仅说明模型预测出的类别分布，不代表实际缺陷总量或真实精度。")
                st.dataframe(pd.DataFrame({"缺陷类型": counts.index, "数量": counts.values}), hide_index=True, use_container_width=True)
            csv_data = table.to_csv(index=False).encode("utf-8-sig")
            report = json.dumps({"generated_at": datetime.now().astimezone().isoformat(), "records": rows, "errors": failures}, ensure_ascii=False, indent=2).encode("utf-8")
            d1,d2 = st.columns(2)
            with d1:
                st.download_button("↓ 下载 CSV 结果（Excel 可打开）", csv_data, "steel_batch_report.csv", "text/csv", use_container_width=True)
            with d2:
                st.download_button("↓ 下载 JSON 检测报告", report, "steel_batch_report.json", "application/json", use_container_width=True)
        if failures:
            with st.expander(f"有 {len(failures)} 张图片识别失败，查看原因"):
                st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
    else:
        st.info("上传多张图片，点击「开始批量检测」，这里会出现完整结果、统计图和可下载的 CSV / JSON 报告。")

else:
    section_header("MODEL INTELLIGENCE", "模型训练与运行分析", "训练信息读取自本地模型文件和配置文件；这里不重新训练模型。")
    accuracy = bundle["validation_accuracy"]
    a,b,c,d = st.columns(4)
    a.metric("模型架构", "ResNet18")
    b.metric("模型类别", f"{len(bundle['classes'])} 类")
    c.metric("最佳验证准确率", f"{accuracy:.2%}")
    d.metric("最佳 Epoch", f"{bundle['best_epoch']}")
    st.info("该准确率来自按 80/20 划分的验证集（360 张），用于选择最佳模型，并不是独立保留的测试集准确率，也不能直接当作实际工业现场准确率。")
    config = bundle["config"]
    history = config.get("history", [])
    if history:
        frame = pd.DataFrame(history).set_index("epoch")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### 损失变化")
            st.line_chart(frame[["train_loss","val_loss"]].rename(columns={"train_loss":"训练损失","val_loss":"验证损失"}), use_container_width=True)
        with right:
            st.markdown("#### 训练与验证准确率")
            st.line_chart(frame[["train_acc_pct","val_acc_pct"]].rename(columns={"train_acc_pct":"训练准确率 %","val_acc_pct":"验证准确率 %"}), use_container_width=True)
        with st.expander("查看全部训练轮次数据"):
            st.dataframe(frame, use_container_width=True)
    st.markdown("#### 六种识别类别")
    class_rows = [{"类别代码": code, "中文名称": CLASS_DETAILS[code]["zh"], "英文名称": CLASS_DETAILS[code]["en"], "缺陷描述": CLASS_DETAILS[code]["description"]} for code in bundle["classes"]]
    st.dataframe(pd.DataFrame(class_rows), hide_index=True, use_container_width=True)
    with st.expander("模型文件与技术参数", expanded=True):
        st.write("**模型权重：** `../trained_models/steel_resnet18_best.pth`")
        st.write("**模型配置：** `../trained_models/steel_resnet18_config.json`")
        st.write(f"**输入尺寸：** {bundle['size'][0]} × {bundle['size'][1]}")
        st.write("**预处理：** 转灰度图 → Resize → ToTensor → Normalize(mean=0.5, std=0.5)")
        st.write("**推理：** CPU / PyTorch / Softmax")
        st.write("**模型：** ImageNet 预训练 ResNet18，灰度第一层使用 RGB 权重相加转换，冻结特征提取部分，仅训练最后分类层。")
        st.write("**隐私：** 无需外部 API；图片不主动上传互联网。")
    st.caption("数据集：NEU-CLS，六类钢材表面缺陷，每类 300 张。应用仅做整张图分类，不执行像素级分割或精确缺陷位置检测。")

st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
st.divider()
st.caption("© SteelSight · 课程项目5 · Streamlit + PyTorch · 仅供教学演示和研究")
