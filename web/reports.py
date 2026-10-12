"""Generate local PDF reports. Font comes from ReportLab CID font, not an external download."""
from __future__ import annotations

import io
from collections import Counter
from datetime import datetime
from html import escape
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
from PIL import Image, ImageOps

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
FONT = "STSong-Light"
NAVY = colors.HexColor("#12304A")
CYAN = colors.HexColor("#087DAD")
PALE = colors.HexColor("#F1F7FB")
MUTED = colors.HexColor("#637A8F")

STYLES = {
    "h1": ParagraphStyle("SS-h1", fontName=FONT, fontSize=21, leading=30, textColor=NAVY, spaceAfter=11),
    "h2": ParagraphStyle("SS-h2", fontName=FONT, fontSize=12.5, leading=20, textColor=NAVY, spaceBefore=12, spaceAfter=8),
    "body": ParagraphStyle("SS-body", fontName=FONT, fontSize=9.5, leading=16, textColor=NAVY),
    "muted": ParagraphStyle("SS-muted", fontName=FONT, fontSize=8, leading=13, textColor=MUTED),
    "cell": ParagraphStyle("SS-cell", fontName=FONT, fontSize=8, leading=12, textColor=NAVY),
}


def para(value: Any, style="body"):
    return Paragraph(escape(str(value)), STYLES[style])


def _table(values, widths=None):
    table = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), PALE), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, PALE]),
        ("VALIGN", (0,0), (-1,-1), "TOP"), ("LEFTPADDING", (0,0), (-1,-1), 9),
        ("RIGHTPADDING", (0,0), (-1,-1), 9), ("TOPPADDING", (0,0), (-1,-1), 7),
        ("BOTTOMPADDING", (0,0), (-1,-1), 7), ("LINEBELOW", (0,0), (-1,0), 0.7, CYAN),
    ]))
    return table


def _footer(canvas, doc):
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor("#C8DAE7"))
    canvas.line(19*mm, 19*mm, width-19*mm, 19*mm)
    canvas.setFont(FONT, 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(20*mm, 14*mm, "SteelSight · 课程实验 / 非工业质量认证")
    canvas.drawRightString(width-20*mm, 14*mm, f"{doc.page}")
    canvas.restoreState()


def _build(story):
    out = io.BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, rightMargin=20*mm, leftMargin=20*mm,
                            topMargin=19*mm, bottomMargin=26*mm, title="SteelSight 检测报告")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out.getvalue()


def _intro(title: str, count: int, validation: float | None, model_name: str = "ResNet18"):
    return [para(title,"h1"), para(f"STEELSIGHT / NEU-CLS / {model_name.upper()}", "muted"), Spacer(1, 7),
            para(f"报告生成时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}","muted"),
            para(f"本次分析图片：{count} 张；" +
                 (f"{model_name} 验证集准确率：{validation:.2%}（非独立测试集）" if validation is not None else "报告包含不同模型的历史结果，未提供统一准确率"), "muted"),
            Spacer(1, 10)]


def _disclaimer(model_name="ResNet18"):
    return [Spacer(1, 13), para("使用说明与局限", "h2"),
            para(f"本报告展示 {model_name} 六分类模型对整张图片的预测结果。Softmax 概率不等于结果正确率；"
                 "不支持无缺陷判定、缺陷定位、面积测量或工业验收。对未知来源图片请人工复核。", "muted")]


def make_single_pdf(filename: str, result: dict[str, Any], original_image: Image.Image, validation: float,
                    model_name: str = "ResNet18") -> bytes:
    story = _intro("钢材表面缺陷 · 单图分析报告", 1, validation, model_name)
    story += [para("检测结论", "h2"), para(f"文件：{filename}"),
              para(f"预测类别：{result['name']}（{result['code']} / {result['en']}）"),
              para(f"模型预测概率：{result['confidence']:.2%}    推理耗时：{result['inference_ms']:.1f} ms")]
    view = ImageOps.exif_transpose(original_image).convert("RGB")
    view.thumbnail((660, 430))
    img_data = io.BytesIO()
    view.save(img_data, "PNG")
    story.append(Spacer(1, 10))
    scale = min(140*mm/view.width, 78*mm/view.height, 1.0)
    story.append(RLImage(img_data, width=view.width*scale, height=view.height*scale))
    story += [para("六类预测概率", "h2")]
    rows = [[para("缺陷类别","cell"),para("分类代码","cell"),para("预测概率","cell")]]
    from steel_core import CLASS_DETAILS
    for code, prob in sorted(result["probabilities"].items(), key=lambda x:x[1], reverse=True):
        rows.append([para(CLASS_DETAILS[code]["zh"], "cell"),para(code,"cell"),para(f"{prob:.2%}","cell")])
    story.append(_table(rows, [70*mm, 38*mm, 56*mm]))
    story.extend(_disclaimer(model_name))
    return _build(story)


def make_batch_pdf(records: list[dict[str, Any]], validation: float | None, title: str = "钢材缺陷 · 批量检测报告",
                   model_name: str = "ResNet18") -> bytes:
    story = _intro(title, len(records), validation, model_name)
    if not records:
        story.append(para("没有可报告的检测结果。"))
        return _build(story)
    counts = Counter(row["预测代码"] for row in records)
    story += [para("识别类别分布", "h2")]
    from steel_core import CLASS_DETAILS
    group_rows = [[para("类别","cell"),para("数量","cell")]]
    for code, count in counts.most_common():
        group_rows.append([para(f"{CLASS_DETAILS[code]['zh']} ({code})", "cell"), para(count,"cell")])
    story.append(_table(group_rows, [110*mm, 55*mm]))
    story += [para("逐张检测结果", "h2")]
    rows = [[para(x,"cell") for x in ("序号", "文件名称", "预测类别", "概率")]]
    for i, row in enumerate(records, 1):
        rows.append([para(i,"cell"), para(str(row["文件名称"])[:75],"cell"),
                     para(row["预测类别"],"cell"), para(f"{float(row['预测概率(%)']):.2f}%", "cell")])
    story.append(_table(rows, [13*mm, 92*mm, 39*mm, 21*mm]))
    story.extend(_disclaimer(model_name))
    return _build(story)
