"""SteelSight 3.1 - Offline NEU-CLS three-model comparison platform (Streamlit)."""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

from history_store import (
    initialize, add_record, overview_stats, list_records, get_record,
    read_record_image, delete_records, clear_all, as_export_rows,
)
from reports import make_single_pdf, make_batch_pdf
from steel_core import CLASS_DETAILS, open_safe_image, predict, gradcam_heatmap, load_model_bundle

WEB_DIR = Path(__file__).resolve().parent
PROJECT_DIR = WEB_DIR.parent
DATASET_DIR = PROJECT_DIR / "NEU-CLS"
MODEL_DIR = PROJECT_DIR / "trained_models"
MODEL_TITLES = {"resnet18": "ResNet18 · 迁移学习", "cnn": "基础 CNN · 从零训练", "vgg19": "VGG19 · 迁移学习"}
MODEL_SHORT = {"resnet18": "ResNet18", "cnn": "CNN", "vgg19": "VGG19"}
MODEL_FILES = {key: (MODEL_DIR / f"steel_{key}_best.pth", MODEL_DIR / f"steel_{key}_config.json") for key in MODEL_TITLES}
SNAPSHOT_PATH = WEB_DIR / "validation_snapshot.json"
ALLOWED_TYPES = ["bmp", "png", "jpg", "jpeg", "webp"]
MAX_BATCH = 30
NAV_ITEMS = ["总览看板", "智能识别", "多模型对比", "批量分析", "检测记录", "模型训练", "模型中心"]
CATEGORY_COLOR = {"Cr":"#2a78d8", "In":"#14a2b8", "PS":"#7b77e5", "Pa":"#daa153", "RS":"#d47696", "Sc":"#3bb49f"}

st.set_page_config(page_title="SteelSight | 钢材表面智能视觉", page_icon="🔷", layout="wide", initial_sidebar_state="expanded")

# Visual design: responsive, light surfaces, restrained use of charts and color.
st.markdown("""
<style>
:root {--ink:#172b42; --sub:#60778f; --border:#dbe5ef; --blue:#276fe4; --cyan:#0c9eba;}
.stApp {background:radial-gradient(circle at 88% 2%,#e8f3ff 0%,transparent 24%),#f6f9fd;}
.block-container {max-width:1470px;padding-top:1.8rem;padding-bottom:4rem;}
[data-testid="stSidebar"] {background:#ffffff;border-right:1px solid #e4edf5;}
[data-testid="stSidebar"] .block-container{padding-top:1.1rem;}
[data-testid="stSidebar"] [role="radiogroup"] label{border-radius:9px;padding:6px 7px;transition:background .14s;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#ecf4fb;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#e6f2ff;font-weight:700;}
[data-testid="stMetric"] {background:white;border:1px solid #e2ebf3;border-radius:15px;
  padding:18px 19px;box-shadow:0 7px 22px rgba(37,67,107,.045);}
[data-testid="stMetricLabel"] {color:#667e94;}
[data-testid="stFileUploader"] {border-radius:15px;overflow:hidden;}
[data-testid="stExpander"] {border:1px solid #e1eaf3;border-radius:13px;background:white;}
[data-testid="stAlert"] {border-radius:12px;}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"] {
 background:linear-gradient(105deg,#276ee0,#098dac)!important;border:none!important;
 box-shadow:0 6px 18px #217ac12e;color:white!important;font-weight:650;border-radius:11px;}
.stButton button,.stDownloadButton button {border-radius:11px;min-height:2.7rem;}
h1,h2,h3 {color:var(--ink);letter-spacing:-.03em;}
footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent;}
.hero {border-radius:20px;padding:31px 34px;background:linear-gradient(105deg,#102b4a,#1a4267 59%,#176d86);
 box-shadow:0 14px 32px #162d4c1e;margin-bottom:22px;color:#fff;position:relative;overflow:hidden;}
.hero:after {content:"";position:absolute;width:260px;height:260px;border:1px solid #ffffff21;
 border-radius:100%;right:-42px;top:-100px;box-shadow:0 0 0 42px #ffffff0c,0 0 0 95px #ffffff09;}
.hero-tag {font-size:11px;letter-spacing:.19em;color:#85d8ea;font-weight:800;margin-bottom:12px;}
.hero h1 {color:white!important;font-size:clamp(27px,3vw,37px);line-height:1.4;margin:0 0 6px;font-weight:820;}
.hero p {color:#d2e7f5;margin:7px 0;font-size:13.5px;line-height:1.8;max-width:710px;}
.pill {font-size:11px;background:#ffffff20;border:1px solid #ffffff33;border-radius:99px;
 color:#e9f8ff;display:inline-block;padding:7px 12px;margin-top:13px;}
.title-tag {font-size:11px;font-weight:800;letter-spacing:.14em;color:#15799f;margin-bottom:3px;}
.subtitle {color:#688096;font-size:13px;margin-top:0;margin-bottom:18px;}
.result-card {background:linear-gradient(115deg,#effbfc,#ecf4ff);border:1px solid #cddfeb;
 border-radius:16px;padding:20px 23px;margin-bottom:14px;}
.result-card .label {color:#517890;font-size:12px;font-weight:700;}
.result-card .name {font-size:30px;color:#173954;line-height:1.35;font-weight:800;margin:6px 0;}
.result-card .detail {font-size:13px;color:#47718c;}
.note-card {border:1px solid #e1eaf2;background:#fff;border-radius:14px;padding:15px 18px;
 box-shadow:0 5px 16px #122d4e07;margin-bottom:10px;}
.note-card strong {color:#183b59;font-size:14px;}
.note-card p {color:#6e8295;font-size:12px;line-height:1.7;margin:7px 0 0;}
.brand {font-size:23px;font-weight:820;letter-spacing:-.05em;color:#184067;}
.brand-icon {display:inline-block;background:#1d6395;color:white;padding:5px 10px;
 border-radius:9px;margin-right:8px;font-size:18px;}
.brand-sub {color:#8598ac;font-size:12px;letter-spacing:.06em;}
.section-kicker {color:#177da0;font-size:11px;letter-spacing:.16em;font-weight:800;margin-bottom:4px;}
.pagehead {font-size:29px;font-weight:820;letter-spacing:-.045em;color:#183b58;margin-bottom:5px;}
.tags {color:#688198;font-size:12px;}
[data-testid="stPlotlyChart"] {background:white;border:1px solid #e2ebf4;border-radius:15px;padding:6px;}
@media(max-width:740px){.hero{padding:23px 21px}.hero h1{font-size:25px}.block-container{padding-top:1rem}}
</style>
""", unsafe_allow_html=True)


def escape(s) -> str:
    return html.escape(str(s), quote=True)


def fmt_cat(code: str) -> str:
    d = CLASS_DETAILS[code]
    return f"{d['zh']} · {d['en']}"


def nav_to(value: str, sample: str | None = None):
    st.session_state.nav_page = value
    if sample:
        st.session_state.source_mode = "数据集示例"
        st.session_state.demo_sample = sample
        st.session_state.chosen_sample = sample


def section(tag, title, detail=""):
    st.markdown(f'<div class="section-kicker">{escape(tag)}</div>'
                f'<div class="pagehead">{escape(title)}</div>'
                f'<div class="subtitle">{escape(detail)}</div>', unsafe_allow_html=True)


def hero(title, subtitle, tag="STEELSIGHT · LOCAL AI VISION"):
    st.markdown(f'<div class="hero"><div class="hero-tag">{escape(tag)}</div>'
                f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p>'
                '<div class="pill">● 离线 CPU 推理　 ·　 NEU-CLS 六分类　 ·　 SteelSight 3.1</div></div>',
                unsafe_allow_html=True)


def note(title: str, description: str):
    st.markdown(f'<div class="note-card"><strong>{escape(title)}</strong><p>{escape(description)}</p></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="正在加载本地分类模型…")
def get_model(model_path: str, stamp: int, config_path: str, config_stamp: int):
    return load_model_bundle(Path(model_path), Path(config_path))


@st.cache_data(show_spinner=False, max_entries=160)
def infer_cached(payload: bytes, model_key: str, stamp: int, cfg_stamp: int):
    mp, cp = MODEL_FILES[model_key]
    return predict(payload, get_model(str(mp), stamp, str(cp), cfg_stamp))


@st.cache_data(show_spinner=False, max_entries=12)
def heatmap_cached(payload: bytes, model_key: str, stamp: int, cfg_stamp: int):
    mp, cp = MODEL_FILES[model_key]
    return gradcam_heatmap(payload, get_model(str(mp), stamp, str(cp), cfg_stamp))


def model_signature() -> str:
    return f"{active_key}@{model_stamp}"


def save_history(filename, payload, image, result, source="上传", batch_id=None):
    if st.session_state.get("record_enabled", True):
        return add_record(filename, image, payload, result, model_signature(), source, batch_id,
                          save_image=st.session_state.get("image_enabled", True))
    return None


def csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def row_result(name: str, prediction: dict):
    d = {"文件名称": name, "预测代码": prediction["code"],
         "预测类别": prediction["name"], "预测概率(%)": round(prediction["confidence"]*100,2),
         "尺寸": f"{prediction['image_size'][0]}×{prediction['image_size'][1]}",
         "耗时(ms)": round(prediction["inference_ms"],1)}
    for code,p in prediction["probabilities"].items():
        d[f"{code}概率(%)"] = round(p*100,2)
    return d


def plot_probs(prediction: dict):
    pairs = sorted(prediction["probabilities"].items(), key=lambda x:x[1])
    codes = [k for k,_ in pairs]
    values = [float(v)*100 for _,v in pairs]
    fig = go.Figure(go.Bar(x=values,y=[CLASS_DETAILS[k]["zh"] for k in codes],orientation="h",
                           marker_color=[CATEGORY_COLOR[k] for k in codes],
                           text=[f"{x:.2f}%" for x in values],textposition="outside",cliponaxis=False,
                           hovertemplate="预测概率 %{x:.2f}%<extra></extra>"))
    fig.update_layout(height=305,margin=dict(l=12,r=65,t=8,b=12),xaxis=dict(range=[0,112],showgrid=True,
                      gridcolor="#ebf0f6",ticksuffix="%",zeroline=False),yaxis=dict(title=None),
                      showlegend=False,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Arial",size=12,color="#2d4964"))
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})


def plot_donut(counts: dict, title: str = "类别分布"):
    if not counts:
        st.info("暂无记录。识别时开启本地历史保存，即可在这里显示统计。")
        return
    codes = [c for c in CLASS_DETAILS if counts.get(c,0)>0]
    df = pd.DataFrame({"类别":[CLASS_DETAILS[c]["zh"] for c in codes],
                       "数量":[counts[c] for c in codes],"颜色":[CATEGORY_COLOR[c] for c in codes]})
    fig = go.Figure(go.Pie(labels=df["类别"],values=df["数量"],hole=.70,sort=False,
                           marker=dict(colors=df["颜色"],line=dict(color="#fff",width=3)),
                           textinfo="percent",hovertemplate="%{label}: %{value} 张 (%{percent})<extra></extra>"))
    fig.update_layout(height=310,margin=dict(l=12,r=12,t=8,b=8),showlegend=True,
                      legend=dict(orientation="h",y=-.05,x=.5,xanchor="center",font=dict(size=11)),
                      annotations=[dict(text=f"<b>{sum(counts.values())}</b><br><span style='font-size:12px'>累计检测</span>",
                                        x=.5,y=.5,font=dict(size=22,color="#183b59"),showarrow=False)],
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})


def gallery_files() -> dict[str, Path]:
    files = {}
    for code in CLASS_DETAILS:
        folder = DATASET_DIR / code
        if folder.is_dir():
            samples = sorted(folder.glob("*.bmp"), key=lambda p: (len(p.stem),p.stem))
            if samples:
                files[code] = samples[0]
    return files


def read_input(source_mode: str):
    if source_mode == "数据集示例":
        samples = gallery_files()
        if not samples:
            st.warning("未找到项目5根目录下的 NEU-CLS 示例图片。")
            return None
        codes = list(samples)
        default = st.session_state.get("demo_sample")
        selected = st.selectbox("示例缺陷类别", codes, index=codes.index(default) if default in codes else 0,
                                format_func=lambda x:f"{CLASS_DETAILS[x]['zh']} · {x}",key="chosen_sample")
        path = samples[selected]
        try:
            payload = path.read_bytes()
            return path.name,payload,open_safe_image(payload),"数据集示例"
        except (OSError,ValueError) as e:
            st.error(f"加载示例失败：{e}")
            return None
    uploaded = st.file_uploader("上传钢材表面图片",type=ALLOWED_TYPES,
                                help="支持 BMP / PNG / JPG / WebP；单张文件最大 20 MB")
    if uploaded is None:
        return None
    try:
        payload=uploaded.getvalue()
        return uploaded.name,payload,open_safe_image(payload),"上传"
    except ValueError as e:
        st.error(str(e))
        return None


# Discover trained models without pretending that missing checkpoints have been trained.
initialize()
available = [key for key, (mp, _) in MODEL_FILES.items() if mp.is_file()]
if available:
    if st.session_state.get("model_choice") not in available:
        st.session_state.model_choice = available[0]
else:
    st.session_state.pop("model_choice", None)
st.session_state.setdefault("nav_page", NAV_ITEMS[0])
st.session_state.setdefault("source_mode", "上传图片")
st.session_state.setdefault("record_enabled", True)
st.session_state.setdefault("image_enabled", True)

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-icon">◈</span>SteelSight</div>'
                '<div class="brand-sub">INDUSTRIAL VISION STUDIO · 3.0</div>', unsafe_allow_html=True)
    st.divider()
    st.radio("系统导航", NAV_ITEMS, key="nav_page", label_visibility="collapsed")
    st.divider()
    st.markdown("**模型工作台**")
    if available:
        st.selectbox("当前识别模型", available, format_func=lambda k: MODEL_TITLES[k], key="model_choice")
    for k, label in MODEL_TITLES.items():
        st.caption(("✅ " if k in available else "◌ ") + label + (" · 已安装" if k in available else " · 待训练"))
    st.divider()
    st.markdown("**本地工作模式**")
    st.toggle("保存检测历史", key="record_enabled", help="检测时将结果写入本地 SQLite，不发送外部服务")
    st.toggle("保存压缩图片预览", key="image_enabled", disabled=not st.session_state.record_enabled)
    st.caption("运行设备：CPU · 本地离线推理")
    st.caption("权重目录：`../trained_models/`")
    st.divider()
    st.caption("课堂项目5 · 仅限教学研究，不用于工业质量判定。")

if st.session_state.nav_page == "模型训练":
    from training_ui import render as render_training
    render_training()
    st.stop()

if not available:
    section("SETUP REQUIRED", "尚未检测到训练好的模型", "请切换到左侧「模型训练」开始训练。权重将自动保存到项目5/trained_models。")
    st.code(str(MODEL_DIR), language=None)
    st.stop()

active_key = st.session_state.model_choice
MODEL_PATH, CONFIG_PATH = MODEL_FILES[active_key]
model_stamp = MODEL_PATH.stat().st_mtime_ns
config_stamp = CONFIG_PATH.stat().st_mtime_ns if CONFIG_PATH.is_file() else 0
try:
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    bundle = get_model(str(MODEL_PATH), model_stamp, str(CONFIG_PATH), config_stamp)
except Exception as exc:
    st.error(f"{MODEL_SHORT[active_key]} 模型加载失败，请检查对应权重与配置 JSON。")
    st.exception(exc)
    st.stop()
model_name = MODEL_SHORT[active_key]

page = st.session_state.nav_page
stats = overview_stats()

if page == "总览看板":
    hero("让钢材表面纹理，一目了然", "工业视觉课程展示平台：从 CNN / VGG19 / ResNet18 模型预测、同图对比、批量检测、可解释性热力图，到本地历史与分析报告，所有识别均在当前电脑完成。")
    a,b,c,d = st.columns(4,gap="small")
    a.metric("历史检测数量",f"{stats['total']:,}",help="已开启历史保存并成功记录的总数")
    b.metric("已识别的缺陷种类",f"{len(stats['categories'])} / 6")
    c.metric("当前模型验证准确率",f"{bundle['validation_accuracy']:.2%}",help="这是模型选择用的验证集，不是独立测试集")
    d.metric("已训练模型",f"{len(available)} / 3")
    st.write("")
    col1,col2=st.columns([1.08,.92],gap="large")
    with col1:
        st.subheader("快速开始")
        note("单张检测 · Single Inspection","上传一张钢材表面图片或选择课堂数据集内的样本，即可获得六类概率、Top-3 结果和 Grad-CAM 热力图。")
        st.button("开始单图检测  →",type="primary",use_container_width=True,on_click=nav_to,args=("智能识别",))
        note("同图多模型 · Comparison", "同一张图交给多个已训练模型，比较分类结果、预测概率和 CPU 推理耗时。")
        st.button("进入多模型对比  →",use_container_width=True,on_click=nav_to,args=("多模型对比",))
        note("模型训练 · Training Lab", "在网页中选择 CNN、VGG19 或 ResNet18，实时查看训练曲线，自动保存最佳权重。")
        st.button("打开模型训练中心  →",use_container_width=True,on_click=nav_to,args=("模型训练",))
        note("批量分析 · Batch Processing","一次最多处理 30 张图片，显示类别占比、明细表并支持 CSV / JSON / PDF 报告。")
        st.button("进入批量检测  →",use_container_width=True,on_click=nav_to,args=("批量分析",))
    with col2:
        st.subheader("历史缺陷分布")
        plot_donut(stats["categories"])
    st.divider()
    st.subheader("六种钢材表面缺陷")
    st.caption("NEU-CLS 每类 300 张；示例来自课堂数据集，不作为独立测试结果。")
    samples = gallery_files()
    for group in [list(CLASS_DETAILS)[:3],list(CLASS_DETAILS)[3:]]:
        cols = st.columns(3,gap="medium")
        for col,code in zip(cols,group):
            with col:
                d=CLASS_DETAILS[code]
                if code in samples:
                    st.image(str(samples[code]),use_container_width=True)
                st.markdown(f"**{d['zh']}** <span class='tags'> {code} / {d['en']}</span>",unsafe_allow_html=True)
                st.caption(d["description"])
                if code in samples:
                    st.button(f"检测 {code} 示例",key=f"dashboard_{code}",use_container_width=True,
                              on_click=nav_to,args=("智能识别",code))
    st.divider()
    st.subheader("最近检测")
    latest = list_records(limit=8)
    if latest:
        shown = pd.DataFrame([{"时间":r["created_at"].replace("T"," ")[:19],"文件":r["filename"],
                               "类别":r["category_name"],"预测概率":f"{r['confidence']:.2%}"} for r in latest])
        st.dataframe(shown,use_container_width=True,hide_index=True)
    else:
        st.info("还没有检测历史。完成一次识别且开启左侧的“保存检测历史”，这里就会出现记录。")

elif page == "智能识别":
    section("IMAGE INSPECTION", "单张图像智能识别", "上传图片或选用老师的 NEU-CLS 示例数据，查看模型对六种钢材表面缺陷的分类结果。")
    left,right=st.columns([.93,1.07],gap="large")
    with left:
        st.markdown("#### 01 / 图像输入")
        mode=st.radio("图片来源",["上传图片","数据集示例"],horizontal=True,key="source_mode")
        input_value=read_input(mode)
        if input_value:
            filename,payload,image,source=input_value
            st.image(image,caption=f"{filename} · {image.width}×{image.height} · {len(payload)/1024:.1f} KB",use_container_width=True)
            if source=="数据集示例":
                st.caption("课堂数据集内的示例可能参与训练或验证，结果不能作为独立模型评测。")
        else:
            filename,payload,image,source = None,None,None,None
            note("支持的格式", "JPG、JPEG、PNG、BMP、WebP；单张最多 20 MB，图像像素上限 2400 万。")
        perform = st.button(f"✦ 运行 {model_name} 智能识别",type="primary",use_container_width=True,disabled=payload is None)
        if perform and payload is not None:
            try:
                with st.spinner("正在执行本地模型推理…"):
                    result=infer_cached(payload,active_key,model_stamp,config_stamp)
                    record_id=save_history(filename,payload,image,result,source)
                    st.session_state.last_single={"digest":hashlib.sha256(payload).hexdigest(),
                        "model_stamp":model_stamp,"model_key":active_key,"result":result,"id":record_id,"filename":filename}
                st.toast("图片分析完成",icon="✅")
            except Exception as e:
                st.error(f"检测未完成：{e}")
        st.markdown("##### 使用提示")
        st.caption("模型始终输出六种缺陷中的一种，没有“正常无缺陷”类别。请勿将预测概率直接解释为真实正确率。")
    with right:
        st.markdown("#### 02 / AI 识别结果")
        saved=st.session_state.get("last_single")
        is_current=(saved is not None and payload is not None and saved["digest"]==hashlib.sha256(payload).hexdigest()
                    and saved["model_stamp"]==model_stamp and saved.get("model_key")==active_key)
        if is_current:
            result=saved["result"]
            st.markdown(f'<div class="result-card"><div class="label">AI CLASSIFICATION / TOP-1</div>'
                        f'<div class="name">{escape(result["name"])} <span style="font-size:15px;color:#527c96">{escape(result["code"])}</span></div>'
                        f'<div class="detail">{escape(result["en"])} · 预测概率 {result["confidence"]:.2%}</div></div>',
                        unsafe_allow_html=True)
            aa,bb,cc=st.columns(3)
            aa.metric("Top-1 概率",f"{result['confidence']:.2%}")
            bb.metric("单次推理",f"{result['inference_ms']:.0f} ms")
            cc.metric("候选类别","6 类")
            if result["confidence"] < .75:
                st.warning("概率分布较分散，请人工复核；75% 仅为提示阈值，未经可靠性校准。")
            else:
                st.caption("Softmax 概率仅反映当前模型的输出分布，并非真实准确率或质量认证。")
            st.markdown("##### 六类预测概率")
            plot_probs(result)
            top_three = sorted(result["probabilities"].items(),key=lambda x:x[1],reverse=True)[:3]
            st.markdown("**Top-3 候选类别：** " + "　 ·　 ".join(f"{CLASS_DETAILS[c]['zh']} {p:.1%}" for c,p in top_three))
            st.info("**纹理说明：** " + CLASS_DETAILS[result["code"]]["description"])
            export = {"filename":filename,"detected_at":datetime.now().astimezone().isoformat(),"model":model_name,
                      "prediction":result,"warning":"Softmax probability is not calibrated accuracy"}
            ea,eb=st.columns(2)
            ea.download_button("↓ 下载 JSON",json.dumps(export,ensure_ascii=False,indent=2).encode("utf-8"),
                               "steel_single_result.json","application/json",use_container_width=True)
            try:
                pdf_bytes=make_single_pdf(filename,result,image,bundle["validation_accuracy"],model_name=model_name)
                eb.download_button("↓ 下载 PDF 报告",pdf_bytes,"steel_single_report.pdf","application/pdf",use_container_width=True)
            except Exception as e:
                eb.warning(f"PDF 生成失败：{e}")
        else:
            note("等待检测", "在左侧上传钢材图片并点击运行。检测后，这里会展示类别名称、预测概率、详细概率分布、Top-3 和报告下载。")
    if is_current:
        st.divider()
        section("EXPLAINABILITY", "Grad-CAM 可解释性分析", f"通过 {model_name} 的卷积层计算模型关注区域；热力图不是缺陷分割掩码，也不代表缺陷边界。")
        if st.checkbox("生成关注热力图（CPU 下稍慢）",key="show_cam"):
            try:
                with st.spinner("正在生成关注区域…"):
                    heatmap=heatmap_cached(payload,active_key,model_stamp,config_stamp)
                ca,cb=st.columns(2,gap="medium")
                with ca:
                    st.image(image,caption="原始图像",use_container_width=True)
                with cb:
                    st.image(heatmap,caption="Grad-CAM 关注热力图",use_container_width=True)
                st.download_button("↓ 下载 Grad-CAM PNG",heatmap,"steel_gradcam.png","image/png")
            except Exception as e:
                st.warning(f"热力图计算失败：{e}")

elif page == "多模型对比":
    section("MULTI-MODEL STUDIO", "同图多模型智能对比",
            "将同一张图分别交给已训练的 CNN / VGG19 / ResNet18，直观对比预测类别、六分类概率与推理时间。")
    if len(available) < 2:
        st.info("当前只有一个可用模型。请点击左侧「模型训练」，直接在网页训练基础 CNN 和 VGG19；已有 ResNet18 可以继续使用。")
    candidate_keys = st.multiselect("选择参与对比的模型",available,default=available,
                                    format_func=lambda k:MODEL_TITLES[k])
    src=st.radio("图片来源",["上传图片","数据集示例"],horizontal=True,key="compare_source")
    if src == "数据集示例":
        demos=gallery_files()
        demo=st.selectbox("选择图片示例",list(demos),format_func=lambda c:f"{CLASS_DETAILS[c]['zh']} · {c}",key="compare_demo") if demos else None
        cmp_file=demos.get(demo) if demo else None
        cmp_payload=cmp_file.read_bytes() if cmp_file else None
        cmp_filename=cmp_file.name if cmp_file else None
        if cmp_payload: st.caption("来自 NEU-CLS 的图片可能已进入训练或验证集，不构成独立测试。")
    else:
        cmp_upload=st.file_uploader("上传一张钢材纹理图片",type=ALLOWED_TYPES,key="compare_upload")
        cmp_payload=cmp_upload.getvalue() if cmp_upload else None
        cmp_filename=cmp_upload.name if cmp_upload else None
    if cmp_payload:
        try:
            pic=open_safe_image(cmp_payload)
            st.image(pic,caption=cmp_filename,width=280)
        except ValueError as err:
            st.error(str(err))
            cmp_payload=None
    if st.button("✦ 对所有选中模型进行识别",type="primary",disabled=not cmp_payload or not candidate_keys,
                 use_container_width=True):
        outputs={}
        for key in candidate_keys:
            path, config_file = MODEL_FILES[key]
            try:
                with st.spinner(f"正在运行 {MODEL_SHORT[key]}…"):
                    stamp=path.stat().st_mtime_ns
                    conf_stamp=config_file.stat().st_mtime_ns if config_file.is_file() else 0
                    outputs[key]=infer_cached(cmp_payload,key,stamp,conf_stamp)
            except Exception as err:
                st.error(f"{MODEL_SHORT[key]} 推理失败：{err}")
        st.session_state.cmp_results={"hash":hashlib.sha256(cmp_payload).hexdigest(),
                                      "results":outputs,"filename":cmp_filename}
    last=st.session_state.get("cmp_results")
    if last and cmp_payload and last["hash"]==hashlib.sha256(cmp_payload).hexdigest():
        outputs=last["results"]
        if outputs:
            st.subheader("模型预测对比")
            cols=st.columns(len(outputs))
            rows=[]
            for (key,result),col in zip(outputs.items(),cols):
                with col:
                    st.metric(MODEL_SHORT[key],result["name"],f"Top-1 {result['confidence']:.2%}",delta_color="off")
                    st.caption(f"推理耗时：{result['inference_ms']:.1f} ms")
                rows.append({"模型":MODEL_SHORT[key],"类别":result["name"],"代号":result["code"],
                             "Top-1 概率":round(100*result["confidence"],2),
                             "CPU 推理毫秒":result["inference_ms"]})
            st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
            heat=pd.DataFrame({MODEL_SHORT[key]:[100*result["probabilities"][code] for code in CLASS_DETAILS]
                               for key,result in outputs.items()},index=[CLASS_DETAILS[code]["zh"] for code in CLASS_DETAILS])
            fig=px.imshow(heat.values,x=list(heat.columns),y=list(heat.index),text_auto=".1f",
                          color_continuous_scale="Blues",aspect="auto",labels={"color":"概率 %"})
            fig.update_layout(height=380,margin=dict(l=10,r=10,t=25,b=15),xaxis_title="模型",yaxis_title="缺陷类别")
            st.plotly_chart(fig,use_container_width=True)
            st.download_button("↓ 下载多模型对比 CSV",csv_bytes(rows),"steel_models_compare.csv","text/csv")
            st.caption("Softmax 概率不等于校准后的真实性能；不同模型的概率和单次运行耗时不能直接当作严格性能基准。")
    st.divider()
    st.subheader("模型配置和验证表现")
    comparison_rows=[]
    for key,title in MODEL_TITLES.items():
        mp,cp=MODEL_FILES[key]
        if mp.is_file():
            try:
                cfg=json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
                comparison_rows.append({"模型":MODEL_SHORT[key],"状态":"已训练",
                    "最佳验证准确率":f"{cfg['validation_accuracy']:.2%}" if 'validation_accuracy' in cfg else "未记录",
                    "最佳 Epoch":cfg.get("best_epoch","未记录"),
                    "可训练参数量":cfg.get("trainable_parameters","未记录")})
            except (OSError,ValueError,KeyError):
                comparison_rows.append({"模型":MODEL_SHORT[key],"状态":"配置有误",
                                        "最佳验证准确率":"—","最佳 Epoch":"—","可训练参数量":"—"})
        else:
            comparison_rows.append({"模型":MODEL_SHORT[key],"状态":"待训练",
                                    "最佳验证准确率":"—","最佳 Epoch":"—","可训练参数量":"—"})
    st.dataframe(pd.DataFrame(comparison_rows),hide_index=True,use_container_width=True)
    st.caption("所有模型使用同一 NEU-CLS 80/20 分层划分（随机种子 42）。这些都是模型选择后的验证集成绩，不是独立测试集成绩。")

elif page == "批量分析":
    section("BATCH PROCESSING","批量图像分析",f"一次支持最多 {MAX_BATCH} 张图像，自动执行模型推理、分类统计和报告导出。")
    uploaded=st.file_uploader("批量导入图片",type=ALLOWED_TYPES,accept_multiple_files=True,key="batch_inputs")
    if uploaded:
        st.caption(f"已选择 {len(uploaded)} 张。请确认数据无误后开始批量识别。")
    if uploaded and len(uploaded)>MAX_BATCH:
        st.error(f"一次不能超过 {MAX_BATCH} 张图片，请调整选择。")
    eligible=bool(uploaded) and len(uploaded)<=MAX_BATCH
    if st.button("✦ 开始批量识别",type="primary",use_container_width=True,disabled=not eligible):
        results,errors,previews=[],[],[]
        batch_id=uuid.uuid4().hex
        progress=st.progress(0,text="正在准备...")
        for i,item in enumerate(uploaded):
            try:
                blob=item.getvalue()
                pic=open_safe_image(blob)
                output=infer_cached(blob,active_key,model_stamp,config_stamp)
                save_history(item.name,blob,pic,output,source="批量上传",batch_id=batch_id)
                results.append(row_result(item.name,output))
                if len(previews)<6:
                    thumb=pic.copy()
                    thumb.thumbnail((340,220))
                    previews.append((item.name,thumb,output["name"],output["confidence"]))
            except Exception as exc:
                errors.append({"文件名称":item.name,"问题":str(exc)})
            progress.progress((i+1)/len(uploaded),text=f"已处理 {i+1} / {len(uploaded)}")
        progress.empty()
        st.session_state.last_batch={"key":[(x.name,hashlib.sha256(x.getvalue()).hexdigest()) for x in uploaded],
                                      "model_stamp":model_stamp,"model_key":active_key,"results":results,"errors":errors,"previews":previews}
        st.toast(f"批量完成：成功 {len(results)} / {len(uploaded)}",icon="✅")
    batch=st.session_state.get("last_batch")
    current_key=[(x.name,hashlib.sha256(x.getvalue()).hexdigest()) for x in uploaded] if eligible else None
    if batch and current_key==batch["key"] and batch["model_stamp"]==model_stamp and batch.get("model_key")==active_key:
        rows=batch["results"]
        errors=batch["errors"]
        if rows:
            df=pd.DataFrame(rows)
            counts=df["预测代码"].value_counts().to_dict()
            q1,q2,q3,q4=st.columns(4)
            q1.metric("成功检测",len(rows))
            q2.metric("失败图像",len(errors))
            q3.metric("涉及缺陷种类",len(counts))
            q4.metric("平均最高预测概率",f"{df['预测概率(%)'].mean():.1f}%")
            col1,col2=st.columns([.86,1.14],gap="large")
            with col1:
                st.subheader("类别预测分布")
                plot_donut(counts)
            with col2:
                st.subheader("识别结果明细")
                filter_code=st.selectbox("按类别筛选",["全部"]+list(CLASS_DETAILS),format_func=lambda v:"全部类别" if v=="全部" else CLASS_DETAILS[v]["zh"],key="batch_filter")
                display=df if filter_code=="全部" else df[df["预测代码"]==filter_code]
                st.dataframe(display,use_container_width=True,hide_index=True,height=305)
            st.subheader("样本预览")
            for start in range(0,len(batch["previews"]),3):
                cols=st.columns(3,gap="medium")
                for col,(fname,thumb,name,prob) in zip(cols,batch["previews"][start:start+3]):
                    with col:
                        st.image(thumb,use_container_width=True)
                        st.caption(f"{fname} · {name} {prob:.1%}")
            st.markdown("#### 结果导出")
            e1,e2,e3=st.columns(3)
            e1.download_button("↓ CSV 数据表",csv_bytes(rows),"steel_batch_results.csv","text/csv",use_container_width=True)
            e2.download_button("↓ JSON 结果",json.dumps({"results":rows,"errors":errors},ensure_ascii=False,indent=2).encode("utf-8"),
                               "steel_batch_results.json","application/json",use_container_width=True)
            try:
                e3.download_button("↓ PDF 分析报告",make_batch_pdf(rows,bundle["validation_accuracy"],model_name=model_name),
                                   "steel_batch_report.pdf","application/pdf",use_container_width=True)
            except Exception as exc:
                e3.warning(f"PDF 生成失败：{exc}")
        if errors:
            with st.expander(f"查看 {len(errors)} 项失败原因"):
                st.dataframe(pd.DataFrame(errors),use_container_width=True,hide_index=True)
    else:
        note("批量工作台已就绪", "上传两张或更多图片，然后点击开始批量识别。分析完成后可查看分布图、明细表、图片缩略图并下载报告。")

elif page == "检测记录":
    section("INSPECTION ARCHIVE","本地检测记录", "检测历史保存在 web/data 的 SQLite 数据库中，仅在这台电脑上可访问。支持筛选、查看、报告下载和删除。")
    r1,r2,r3=st.columns(3)
    r1.metric("历史总记录",str(stats["total"]))
    r2.metric("活跃检测日期",str(stats["active_days"]))
    r3.metric("平均最高预测概率",f"{stats['average_confidence']:.2%}" if stats["average_confidence"] is not None else "—")
    f1,f2=st.columns([.38,.62])
    with f1:
        category=st.selectbox("缺陷分类",["全部"]+list(CLASS_DETAILS),format_func=lambda x:"全部类别" if x=="全部" else f"{CLASS_DETAILS[x]['zh']} ({x})")
    with f2:
        search=st.text_input("按文件名检索",placeholder="输入名称关键词，例如 Sc_1")
    records=list_records(limit=2000,category=None if category=="全部" else category,text=search)
    st.caption(f"显示 {len(records)} 条记录（最多展示最近 2000 条，筛选在数据库中完成）。")
    if records:
        rendered=[{"时间":r["created_at"].replace("T"," ")[:19],"文件名":r["filename"],
                   "分类":r["category_name"],"概率":f"{r['confidence']:.2%}",
                   "耗时":f"{r['inference_ms']:.0f} ms"} for r in records]
        st.dataframe(pd.DataFrame(rendered),hide_index=True,use_container_width=True,height=320)
        a,b=st.columns(2)
        a.download_button("↓ 导出筛选结果 CSV",csv_bytes(as_export_rows(records)),
                          "steel_history.csv","text/csv",use_container_width=True)
        try:
            b.download_button("↓ 导出历史 PDF",make_batch_pdf([
                {"文件名称":r["filename"],"预测代码":r["category_code"],
                 "预测类别":r["category_name"],"预测概率(%)":r["confidence"]*100} for r in records[:300]],
                 None,title="SteelSight · 历史检测报告（最多 300 条）",model_name="混合模型"),
                 "steel_history.pdf","application/pdf",use_container_width=True)
        except Exception as e:
            b.warning(f"报告导出失败：{e}")
        label_map={r["id"]:f"{r['created_at'][:19].replace('T',' ')} · {r['filename']} · {r['category_name']}" for r in records}
        chosen=st.selectbox("查看一条完整记录",list(label_map),format_func=lambda k:label_map[k])
        record=get_record(chosen)
        if record:
            c1,c2=st.columns([.42,.58],gap="large")
            with c1:
                payload=read_record_image(record)
                if payload:
                    st.image(payload,caption="本地压缩预览图",use_container_width=True)
                else:
                    st.info("该条记录没有保存图片预览。")
            with c2:
                st.markdown(f"### {escape(record['category_name'])} · {escape(record['category_code'])}")
                st.metric("模型最高预测概率",f"{record['confidence']:.2%}")
                st.caption("模型版本："+record["model_signature"])
                probs=json.loads(record["probabilities_json"])
                plot_probs({"probabilities":probs})
            st.button("删除所选记录",key="delete_one",on_click=lambda i=chosen:delete_records([i]))
    else:
        st.info("没有符合筛选条件的检测记录。")
    st.divider()
    with st.expander("历史数据管理 / 危险操作"):
        st.warning("清空后无法恢复，包含 web/data/images 中保存的本地压缩预览图。模型和老师原始数据集不会受影响。")
        confirm=st.checkbox("我确认要永久清空全部检测历史",key="confirm_clear")
        if st.button("清空全部历史",type="secondary",disabled=not confirm):
            amount=clear_all()
            st.success(f"已删除 {amount} 条记录和对应的图片预览。")
            st.rerun()

else:
    section("MODEL INTELLIGENCE","模型评估与技术说明","展示训练脚本生成的真实历史数据、类别说明和推理配置。此页面不会重新训练模型。")
    k1,k2,k3,k4=st.columns(4)
    k1.metric("模型架构",model_name)
    k2.metric("最佳验证准确率",f"{bundle['validation_accuracy']:.2%}")
    k3.metric("最佳训练轮次",str(bundle["best_epoch"]))
    k4.metric("输出类别","6")
    st.warning("上方准确率来自用于选择最佳轮次的验证集（360 张），并非独立测试集或真实工业准确率。")
    config=bundle.get("config") or {}
    history=config.get("history",[])
    if history:
        frame=pd.DataFrame(history)
        cl,cr=st.columns(2,gap="large")
        with cl:
            st.subheader("训练损失变化")
            fig=go.Figure()
            for label,col,color in [("训练损失","train_loss","#226cdb"),("验证损失","val_loss","#19a5b9")]:
                fig.add_trace(go.Scatter(x=frame["epoch"],y=frame[col],mode="lines+markers",name=label,
                                         line=dict(color=color,width=3),marker=dict(size=5)))
            fig.update_layout(height=310,margin=dict(l=10,r=10,t=15,b=12),paper_bgcolor="white",plot_bgcolor="white",
                              xaxis_title="Epoch",yaxis_title="Loss",legend=dict(orientation="h",y=1.13),
                              font=dict(color="#2d4b63"))
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        with cr:
            st.subheader("训练 / 验证准确率")
            fig=go.Figure()
            for label,col,color in [("训练准确率","train_acc_pct","#226cdb"),("验证准确率","val_acc_pct","#19a5b9")]:
                fig.add_trace(go.Scatter(x=frame["epoch"],y=frame[col],mode="lines+markers",name=label,
                                         line=dict(color=color,width=3),marker=dict(size=5)))
            fig.update_layout(height=310,margin=dict(l=10,r=10,t=15,b=12),paper_bgcolor="white",plot_bgcolor="white",
                              xaxis_title="Epoch",yaxis_title="准确率 (%)",legend=dict(orientation="h",y=1.13),
                              font=dict(color="#2d4b63"))
            st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
        with st.expander("查看全部训练 Epoch 记录"):
            st.dataframe(frame,hide_index=True,use_container_width=True)
    else:
        st.info("配置文件未提供训练历史，因此暂时不展示训练曲线。")
    if active_key == "resnet18" and SNAPSHOT_PATH.is_file():
        try:
            snapshot=json.loads(SNAPSHOT_PATH.read_text("utf-8"))
            matches=(snapshot["class_names"]==bundle["classes"] and
                     snapshot["best_epoch"]==bundle["best_epoch"] and
                     abs(snapshot["validation_accuracy"]-bundle["validation_accuracy"])<1e-5)
            if matches:
                st.subheader("训练运行记录 · 混淆矩阵")
                st.caption("数据来源：本次训练的终端输出快照。横轴预测类别、纵轴真实类别；并非独立测试集。")
                confusion=np.asarray(snapshot["confusion_matrix"])
                labels=[CLASS_DETAILS[c]["zh"] for c in bundle["classes"]]
                fig=px.imshow(confusion,x=labels,y=labels,text_auto=True,color_continuous_scale="Blues",aspect="auto")
                fig.update_layout(height=390,margin=dict(l=10,r=10,t=25,b=10),
                                  xaxis_title="预测类别",yaxis_title="真实类别",coloraxis_showscale=False,
                                  paper_bgcolor="white",font=dict(color="#284966"))
                st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
            else:
                st.caption("本地混淆矩阵快照不属于当前模型版本，已自动隐藏，避免展示错误评价结果。")
        except (ValueError,KeyError,TypeError):
            st.caption("模型评价快照不可读取。")
    if active_key != "resnet18":
        metrics = config.get("metrics", {})
        if metrics.get("confusion_matrix"):
            st.subheader(f"{model_name} · 验证集混淆矩阵")
            st.caption("来自训练脚本在最佳验证模型上的真实预测；不是独立测试集结果。")
            matrix=np.asarray(metrics["confusion_matrix"],dtype=int)
            labels=[CLASS_DETAILS[c]["zh"] for c in bundle["classes"]]
            fig=px.imshow(matrix,x=labels,y=labels,text_auto=True,color_continuous_scale="Blues",aspect="auto")
            fig.update_layout(height=390,margin=dict(l=10,r=10,t=25,b=10),
                              xaxis_title="预测类别",yaxis_title="真实类别",coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
            m1,m2,m3=st.columns(3)
            m1.metric("宏平均 Precision",f"{metrics['precision_macro']:.2%}")
            m2.metric("宏平均 Recall",f"{metrics['recall_macro']:.2%}")
            m3.metric("宏平均 F1",f"{metrics['f1_macro']:.2%}")
    st.divider()
    st.subheader("课堂三模型概况")
    rows=[]
    for key,title in MODEL_TITLES.items():
        path,cfg_path=MODEL_FILES[key]
        cfg=json.loads(cfg_path.read_text("utf-8")) if cfg_path.is_file() else {}
        rows.append({"模型":MODEL_SHORT[key],"训练状态":"已保存" if path.is_file() else "待训练",
                     "验证准确率":f"{cfg['validation_accuracy']:.2%}" if 'validation_accuracy' in cfg and path.is_file() else "—",
                     "最佳轮次":cfg.get("best_epoch","—") if path.is_file() else "—"})
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    st.caption("基础 CNN、VGG19 只有训练并导出权重后才会出现实际成绩。")
    st.subheader("类别字典 · NEU-CLS")
    descriptions=[{"代码":c,"中文类别":CLASS_DETAILS[c]["zh"],"英文类别":CLASS_DETAILS[c]["en"],
                   "特征说明":CLASS_DETAILS[c]["description"]} for c in bundle["classes"]]
    st.dataframe(pd.DataFrame(descriptions),hide_index=True,use_container_width=True)
    st.subheader("模型处理流程")
    c1,c2,c3,c4=st.columns(4)
    for col,title,desc in zip((c1,c2,c3,c4),
                              ("01 · 输入图像","02 · 预处理",f"03 · {model_name}","04 · 六分类结果"),
                              ("NEU-CLS / 上传文件","灰度 → 224×224 → 归一化","ImageNet 特征提取 + 分类头","Softmax 概率 + Top-1")):
        with col: note(title,desc)
    with st.expander("详细技术参数",expanded=True):
        st.write(f"**输入通道：** 1（灰度）　|　**输入尺寸：** {bundle['size'][0]}×{bundle['size'][1]}")
        st.write(f"**归一化均值：** {bundle['mean']}　|　**标准差：** {bundle['std']}")
        st.write("**训练方式：** " + str(config.get("training") or ("基础 CNN 从零训练" if active_key == "cnn" else "冻结 ImageNet 预训练特征，训练分类层")))
        st.write("**训练数据：** NEU-CLS 共 1800 张，按类别分层划分 1440 张训练、360 张验证（80:20）。")
        st.write("**推理环境：** Python 3.14 / PyTorch CPU / Streamlit；推理不需要外部云端服务。")
        st.write(f"**模型权重：** `项目5/trained_models/{MODEL_PATH.name}`")
        st.write("**限制：** 本模型是整图缺陷分类器，不支持正常无缺陷判定、缺陷定位或工业质量认证。")
    with st.expander("查看原始模型配置 JSON"):
        st.json(config)

st.divider()
st.caption("SteelSight 3.1 · 项目5 钢材表面缺陷六分类 · 本地离线实验平台 · Streamlit × PyTorch")
