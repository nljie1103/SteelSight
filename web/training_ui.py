"""SteelSight 3.1 model training dashboard (rendered inside main Streamlit app)."""
import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from training_manager import active_job, start_job, stop_job, list_jobs, run_state, tail_log

ROOT=Path(__file__).resolve().parent.parent
MODELS={'cnn':'基础 CNN · 从零训练','vgg19':'VGG19 · 冻结预训练主干','resnet18':'ResNet18 · 冻结预训练主干'}
WEIGHTS={'vgg19':'vgg19-dcbb9e9d.pth','resnet18':'resnet18-f37072fd.pth'}
STATUS={'starting':'启动中','running':'训练中','completed':'已完成','failed':'训练失败','stopped':'已停止'}


def has_model(model):return (ROOT/'trained_models'/f'steel_{model}_best.pth').exists()


def run_panel(job):
    data=run_state(job)
    if not data:
        st.info('训练任务正在启动，稍后自动更新。')
        return
    label=STATUS.get(data.get('status'),'未知')
    if data.get('status')=='completed':st.success('训练完成，模型与 JSON 配置已经保存。')
    elif data.get('status')=='failed':st.error('训练失败：'+data.get('message','请查看日志'))
    elif data.get('status')=='stopped':st.warning(data.get('message','训练已停止'))
    else:st.info('模型训练正在后台运行。刷新页面不会中断，关闭网页也不会自动停止训练。')
    c1,c2,c3,c4=st.columns(4)
    c1.metric('当前状态',label)
    c2.metric('当前轮次',f"{data.get('epoch',0)} / {data.get('epochs','—')}")
    c3.metric('最佳验证准确率',f"{data['best_accuracy']:.2%}" if data.get('best_accuracy') is not None else '—')
    c4.metric('总体进度',f"{data.get('progress',0)*100:.1f}%")
    st.progress(min(1.,max(0.,float(data.get('progress',0)))),text=data.get('message','正在准备'))
    st.caption(f"阶段：{data.get('stage','—')}　 ·　任务 ID：{job[:12]}　 ·　启动时间：{data.get('started_at','—')}")
    rows=data.get('history') or []
    if rows:
        df=pd.DataFrame(rows)
        a,b=st.columns(2)
        with a:
            fig=go.Figure()
            for col,label,color in [('train_loss','训练 Loss','#2563eb'),('val_loss','验证 Loss','#159aab')]:
                fig.add_trace(go.Scatter(x=df['epoch'],y=df[col],name=label,mode='lines+markers',line=dict(color=color,width=2)))
            fig.update_layout(height=275,margin=dict(l=20,r=20,t=20,b=30),xaxis_title='Epoch',yaxis_title='Loss')
            st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
        with b:
            fig=go.Figure()
            for col,label,color in [('train_acc_pct','训练准确率','#2563eb'),('val_acc_pct','验证准确率','#159aab')]:
                fig.add_trace(go.Scatter(x=df['epoch'],y=df[col],name=label,mode='lines+markers',line=dict(color=color,width=2)))
            fig.update_layout(height=275,margin=dict(l=20,r=20,t=20,b=30),xaxis_title='Epoch',yaxis_title='准确率 (%)')
            st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
        with st.expander('完整 Epoch 训练数据'):
            st.dataframe(df,use_container_width=True,hide_index=True)
            st.download_button('下载训练曲线 CSV',df.to_csv(index=False).encode('utf-8-sig'),
                               f'steel_{data["model"]}_train_history.csv','text/csv',key=f'history_dl_{job}')
    with st.expander('实时终端日志',expanded=data.get('status')=='failed'):
        st.code(tail_log(job,120) or '等待日志输出…',language='text')
        logfile=Path(__file__).resolve().parent/'data'/'training_runs'/job/'train.log'
        if logfile.is_file():
            st.download_button('下载完整训练日志',logfile.read_bytes(),f'train_{job[:8]}.log',
                               'text/plain',key=f'log_dl_{job}')
    if data.get('status') in ('starting','running'):
        if st.button('请求停止训练',key=f'stop_{job}',type='secondary'):
            try:stop_job(job);st.warning('已发送停止请求，将在当前批次结束后停止。')
            except Exception as exc:st.warning(str(exc))
    elif data.get('status')=='completed':
        st.caption('更新模型后可以点击下方刷新，左侧模型列表会识别新权重。')
        if st.button('刷新模型列表并进入识别',key=f'go_{job}',type='primary'):
            st.session_state.nav_page='智能识别'
            st.rerun()


@st.fragment(run_every='3s')
def live_run(job):
    # A fragment refreshes train logs/progress without rerunning the whole page.
    if active_job():pass  # also detects unexpected worker exits
    run_panel(job)


def render():
    st.markdown('<div class="section-kicker">MODEL TRAINING LAB</div>'
                '<div class="pagehead">可视化模型训练中心</div>'
                '<div class="subtitle">NEU-CLS 六分类 · 训练任务在独立 CPU 进程中运行 · 实时进度、Early Stopping、最佳模型保存</div>',
                unsafe_allow_html=True)
    present=sum(has_model(k) for k in MODELS)
    x,y,z=st.columns(3)
    x.metric('本地图片',sum(len(list((ROOT/'NEU-CLS'/k).glob('*.bmp'))) for k in ['Cr','In','Pa','PS','RS','Sc']) if (ROOT/'NEU-CLS').exists() else 0)
    y.metric('已训练模型',f'{present}/3')
    z.metric('计算设备','CPU')
    with st.expander('数据集与训练资源状态',expanded=False):
        for key,title in MODELS.items():
            pre='无需预训练权重' if key=='cnn' else ('已找到 '+WEIGHTS[key] if (ROOT/'pretrained_model'/WEIGHTS[key]).exists() else '缺少 '+WEIGHTS[key])
            st.write(f"**{title}** ：{'✅ 已有六分类模型' if has_model(key) else '◌ 尚未训练'} · {pre}")
        st.caption('图片位于项目5/NEU-CLS；预训练文件位于项目5/pretrained_model；训练结果位于项目5/trained_models。')
    active=active_job()
    st.subheader('01 / 训练配置')
    options=list(MODELS)
    selected=st.selectbox('选择模型',options,format_func=lambda k:MODELS[k],key='training_model')
    if selected=='cnn':st.caption('CNN 无需下载：根据 Notebook 三层卷积结构从随机参数训练。')
    else:st.caption('从老师提供的本地 ImageNet 权重初始化，再冻结特征提取主干进行迁移学习。')
    left,right=st.columns(2)
    with left:
        epochs=st.number_input('最大训练轮数 Epoch',min_value=1,max_value=100,value=30,step=1)
        patience=st.number_input('Early Stopping 耐心值',min_value=1,max_value=50,value=10,step=1)
    with right:
        batch_size=st.selectbox('批次大小 Batch',options=[8,16,32,64],index=2)
        lr=st.selectbox('学习率 Learning Rate',options=[.0001,.0005,.001,.003,.01],index=2,
                        format_func=lambda x:f'{x:.4g}')
    threads=st.slider('CPU 计算线程',1,8,4)
    ready=(ROOT/'NEU-CLS').is_dir() and (selected=='cnn' or (ROOT/'pretrained_model'/WEIGHTS[selected]).is_file())
    already=has_model(selected)
    if already:
        st.warning('该模型已经训练完成。再次训练成功后会替换当前权重，同时备份原权重和配置文件。')
        confirm=st.checkbox('我已了解会更新现有模型，保留自动备份',key='train_confirm')
    else:confirm=True
    if not ready:st.error('本地数据集或预训练权重不完整，无法开始。')
    if active:st.info('已有任务正在运行，本机一次只允许训练一个模型，避免虚拟机内存不足。')
    if st.button('✦ 开始训练并自动保存最佳模型',type='primary',use_container_width=True,
                 disabled=bool(active) or not ready or not confirm):
        try:
            task=start_job(selected,int(epochs),int(batch_size),float(lr),int(patience),int(threads))
            st.session_state['train_job']=task
            st.rerun()
        except Exception as exc:st.error(f'启动失败：{exc}')
    st.divider()
    st.subheader('02 / 训练进度与结果')
    jobs=list_jobs(15)
    if active:
        st.session_state['train_job']=active['job_id']
    chosen=st.session_state.get('train_job')
    ids=[j['job_id'] for j in jobs]
    if ids:
        if chosen not in ids:chosen=ids[0]
        chosen=st.selectbox('查看任务',ids,index=ids.index(chosen),
                            format_func=lambda j:next((f"{MODELS.get(d.get('model'),d.get('model'))} · {STATUS.get(d.get('status'),'启动中')} · {j[:8]}" for d in jobs if d['job_id']==j),j))
        st.session_state['train_job']=chosen
        live_run(chosen)
    else:
        st.info('暂无训练记录。选好模型和参数后点击上方“开始训练”。')
    st.divider()
    st.caption('说明：验证集参与了模型选择，验证准确率不能称为独立测试集准确率。VGG19 在 CPU 虚拟机上可能耗时较久；点击停止后会在下一个检查点退出。')
