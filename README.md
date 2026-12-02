<div align="center">

# 🔍 SteelSight

**钢材表面缺陷智能分类系统**

面向深度学习课程实验的本地化图像分类、模型对比与可视化训练平台。

[![Version](https://img.shields.io/badge/SteelSight-v3.1.0-7356d8?style=for-the-badge)](https://github.com/nljie1103/SteelSight/releases/tag/v3.1.0)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web-FF4B4B?style=for-the-badge&logo=streamlit)](https://streamlit.io/)

</div>

---

## ✨ 核心功能

| 模块 | 功能 |
|:---|:---|
| 🖼️ **智能识别** | 本地上传图像，选择 CNN、VGG19、ResNet18 进行六分类 |
| 📊 **模型分析** | 多模型比较、历史验证指标、Grad-CAM 热力图 |
| 📂 **批量分析** | 批量识别、检测历史与报告导出 |
| 🧠 **训练中心** | 网页配置训练参数、查看进度和日志、保存最佳权重 |

六种类别为裂纹（Cr）、夹杂物（In）、麻点（PS）、斑块（Pa）、轧入氧化皮（RS）、划痕（Sc）。这是图像分类课程项目，不是工业级损伤程度测量工具。

## 🚀 快速开始

原始应用使用 Windows、CPU 版 PyTorch 与 Python 3.14.7。历史依赖未锁定，需自行确认当前兼容版本。

在仓库根目录准备运行环境：

~~~powershell
python -m pip install -r web/requirements.txt
python web/check_system.py
python -m streamlit run web/app.py --server.address 127.0.0.1
~~~

在浏览器打开 http://127.0.0.1:8501 。历史 BAT 启动器依赖原开发电脑的 Python 路径，其他电脑建议用上述命令。

## 🧩 数据与模型

~~~text
SteelSight/
├── web/                       # Streamlit 应用及训练中心
├── NEU-CLS/                   # 外部数据集（需自行准备）
├── pretrained_model/          # 外部 ImageNet 预训练权重
└── trained_models/            # 本地训练权重及配置
~~~

NEU-CLS 原始实验数据包含六类各 300 张图片。CNN 从零训练；VGG19、ResNet18 使用相应预训练权重。历史训练好的权重未找回，本仓库不包含课程数据集、老师 Notebook、个人作业报告或预训练模型。需要准备这些外部资源才能完成相应训练和识别。

## 📈 历史实验结果

| 模型 | 验证准确率 |
|:---|---:|
| CNN | 93.06% |
| VGG19 | 98.89% |
| ResNet18 | 99.44% |

以上是 2026 年 10 月原课程实验记录（360 张验证样本），不是本次复测结果，也不是独立测试集或工业环境性能。运行时数据保存在 web/data，训练结果在 trained_models；请注意备份并避免提交个人图片、日志和模型。

## 📦 版本与授权

历史交付源码按原始时间保存在 Git Tag 和 Releases，v1.0.0、v1.0.1、v2.0.1 为归档用版本映射。已找回的原始 ZIP 字节不变，附件采用 ASCII 文件名，中文原名见 Release 说明；若原始交付包缺失，实机源码提取包将单独标注。最新正式历史版本为 v3.1.0。

历史源码未发现独立许可证，不擅自指定授权协议；第三方组件和数据遵循各自许可。本仓库仅用于私人历史归档，尚未重新运行验证。

## 历史提交说明

历史版本依据留存的真实源码 ZIP 和交付时间重建：每个版本直接继承上一版本，Git diff 体现原件之间的实际增删改。原始开发时未保留 Git 提交对象，因此提交哈希为恢复时生成；不虚构未留存的中间开发过程。旧恢复提交链保存在 archive/pre-linear-recovery-20261202 分支，原有 Release 附件不变。
