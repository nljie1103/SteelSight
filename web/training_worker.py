"""Offline CPU training process for the 3 classroom NEU-CLS models.
No network access, independent of Streamlit reruns. Keeps existing model on failure.
"""
from __future__ import annotations
import argparse, copy, json, os, shutil, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from model_defs import build_model

WEB=Path(__file__).resolve().parent
ROOT=WEB.parent
CLASSES={'Cr','In','PS','Pa','RS','Sc'}
class Stopped(Exception): pass

def stamp():return datetime.now(timezone.utc).isoformat(timespec='seconds')

class Progress:
    def __init__(self,args):
        self.a=args
        self.folder=WEB/'data'/'training_runs'/args.job_id
        self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/'status.json'
        self.stop=self.folder/'stop.request'
        self.state=dict(job_id=args.job_id,model=args.model,status='running',stage='准备数据',
                        message='正在初始化',progress=0.0,epoch=0,epochs=args.epochs,
                        history=[],best_accuracy=None,best_epoch=None,started_at=stamp(),pid=os.getpid(),
                        hyperparameters=dict(epochs=args.epochs,patience=args.patience,
                                             batch_size=args.batch_size,learning_rate=args.learning_rate,
                                             threads=args.threads))
        self.update()
    def update(self,**k):
        self.state.update(k,updated_at=stamp())
        tmp=self.folder/'status.json.tmp'
        tmp.write_text(json.dumps(self.state,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(tmp,self.path)
    def check(self):
        if self.stop.is_file():raise Stopped('用户已停止训练，之前的模型权重不受影响。')
    def phase(self,name,idx,total,lo,hi):
        self.check()
        self.update(stage=name,progress=round(lo+(hi-lo)*idx/max(1,total),4),
                    message=f'{name} {idx}/{total}',stage_done=idx,stage_total=total)


def load_dataset(path):
    tf=transforms.Compose([transforms.Grayscale(num_output_channels=1),transforms.Resize((224,224)),
                           transforms.ToTensor(),transforms.Normalize([.5],[.5])])
    ds=datasets.ImageFolder(str(path),transform=tf)
    if set(ds.classes)!=CLASSES:raise ValueError(f'NEU-CLS 六类目录不完整：{ds.classes}')
    a,b=train_test_split(np.arange(len(ds)),test_size=.2,stratify=ds.targets,random_state=42)
    return ds,a,b

@torch.inference_mode()
def extract(m,loader,p,name,lo,hi):
    m.eval()
    xs,ys=[],[]
    for i,(x,y) in enumerate(loader,1):
        p.check()
        xs.append(m(x).cpu());ys.append(y.cpu())
        if i==1 or i%2==0 or i==len(loader):p.phase(name,i,len(loader),lo,hi)
        if i==1 or i%10==0 or i==len(loader):print(f'{name}: {i}/{len(loader)} batches',flush=True)
    return torch.cat(xs),torch.cat(ys)

@torch.inference_mode()
def evaluate(m,loader):
    m.eval()
    total,n=0.,0
    ys,ps=[],[]
    for x,y in loader:
        z=m(x)
        total+=nn.functional.cross_entropy(z,y,reduction='sum').item()
        n+=len(y);ys.extend(y.tolist());ps.extend(z.argmax(1).tolist())
    yt=np.asarray(ys); yp=np.asarray(ps)
    return total/n,float((yt==yp).mean()*100),yt,yp


def train(p):
    a=p.a
    torch.set_num_threads(a.threads);torch.manual_seed(42);np.random.seed(42)
    ds,tr,va=load_dataset(a.data_dir)
    print(f'{a.model}: data={len(ds)} train={len(tr)} validation={len(va)} classes={ds.classes}',flush=True)
    tloader=DataLoader(Subset(ds,tr.tolist()),batch_size=a.batch_size,shuffle=False,num_workers=0)
    vloader=DataLoader(Subset(ds,va.tolist()),batch_size=a.batch_size,shuffle=False,num_workers=0)
    head_only=a.model!='cnn'
    feature_progress=0.
    if a.model=='cnn':
        model=build_model('cnn',len(ds.classes)); head=model
        train_loader=DataLoader(Subset(ds,tr.tolist()),batch_size=a.batch_size,shuffle=True,num_workers=0)
        train_eval=tloader; val_eval=vloader
    else:
        weights=ROOT/'pretrained_model'/('resnet18-f37072fd.pth' if a.model=='resnet18' else 'vgg19-dcbb9e9d.pth')
        if not weights.exists():raise FileNotFoundError(f'缺少预训练权重：{weights}')
        p.update(stage='加载预训练模型',message=weights.name)
        print('Pretrained weights:',weights,flush=True)
        state=torch.load(weights,map_location='cpu',weights_only=True)
        model=build_model(a.model,len(ds.classes),pretrained_state=state)
        del state
        if a.model=='resnet18':
            for v in model.parameters():v.requires_grad_(False)
            model.fc=nn.Identity()
            feature_progress=.65
            xtr,ytr=extract(model,tloader,p,'提取 ResNet18 训练特征',0,.50)
            xva,yva=extract(model,vloader,p,'提取 ResNet18 验证特征',.50,.65)
            model.fc=nn.Linear(xtr.shape[1],len(ds.classes))
            head=model.fc
        else:
            for v in model.features.parameters():v.requires_grad_(False)
            class VGGFeatures(nn.Module):
                def __init__(self,net):super().__init__();self.net=net
                def forward(self,x):return torch.flatten(self.net.avgpool(self.net.features(x)),1)
            extractor=VGGFeatures(model)
            feature_progress=.73
            xtr,ytr=extract(extractor,tloader,p,'提取 VGG19 训练特征',0,.55)
            xva,yva=extract(extractor,vloader,p,'提取 VGG19 验证特征',.55,.73)
            del extractor
            head=model.classifier
        train_loader=DataLoader(TensorDataset(xtr,ytr),batch_size=a.batch_size,shuffle=True,num_workers=0)
        train_eval=DataLoader(TensorDataset(xtr,ytr),batch_size=a.batch_size,shuffle=False,num_workers=0)
        val_eval=DataLoader(TensorDataset(xva,yva),batch_size=a.batch_size,shuffle=False,num_workers=0)
    # For feature-cache models train/evaluate only the classifier head.
    forward=head if head_only else model
    optimizer=torch.optim.Adam(forward.parameters(),lr=a.learning_rate)
    total_params=sum(q.numel() for q in model.parameters())
    trainable_params=sum(q.numel() for q in model.parameters() if q.requires_grad)
    print(f'parameters total={total_params:,}; trainable={trainable_params:,}',flush=True)
    history=[];best_acc=-1.;best_epoch=0;best_state=None;bad=0
    for epoch in range(1,a.epochs+1):
        p.check();forward.train()
        for j,(x,y) in enumerate(train_loader,1):
            p.check();optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(forward(x),y)
            loss.backward();optimizer.step()
            if j%max(1,len(train_loader)//8)==0 or j==len(train_loader):
                prog=feature_progress+(1-feature_progress)*(epoch-1+j/len(train_loader))/a.epochs
                p.update(stage='训练分类模型',epoch=epoch,progress=round(prog,4),
                         message=f'Epoch {epoch}/{a.epochs} · batch {j}/{len(train_loader)}')
        tl,ta,_,_=evaluate(forward,train_eval)
        vl,va_acc,_,_=evaluate(forward,val_eval)
        history.append(dict(epoch=epoch,train_loss=tl,val_loss=vl,train_acc_pct=ta,val_acc_pct=va_acc))
        if va_acc>best_acc:
            best_acc=va_acc;best_epoch=epoch;bad=0;best_state=copy.deepcopy(forward.state_dict())
        else:bad+=1
        p.update(history=history,best_accuracy=best_acc/100,best_epoch=best_epoch,epoch=epoch,
                 progress=round(feature_progress+(1-feature_progress)*epoch/a.epochs,4),
                 message=f'Epoch {epoch} 完成：验证准确率 {va_acc:.2f}%')
        print(f'Epoch {epoch:02d}/{a.epochs} | loss={tl:.4f}/{vl:.4f} | acc={ta:.2f}/{va_acc:.2f}% | best={best_acc:.2f}%',flush=True)
        if bad>=a.patience:
            print(f'Early stopping after {a.patience} non-improving epochs',flush=True)
            break
    if best_state is None:raise RuntimeError('训练未产生有效权重')
    forward.load_state_dict(best_state)
    p.check();p.update(stage='评估和保存',progress=.98,message='正在计算验证指标、保存模型')
    _,_,true,pred=evaluate(forward,val_eval)
    metrics=dict(accuracy=float(accuracy_score(true,pred)),
                 precision_macro=float(precision_score(true,pred,average='macro',zero_division=0)),
                 recall_macro=float(recall_score(true,pred,average='macro',zero_division=0)),
                 f1_macro=float(f1_score(true,pred,average='macro',zero_division=0)),
                 confusion_matrix=confusion_matrix(true,pred,labels=list(range(len(ds.classes)))).tolist())
    out=ROOT/'trained_models';out.mkdir(exist_ok=True)
    model_file=out/f'steel_{a.model}_best.pth'; config_file=out/f'steel_{a.model}_config.json'
    wip_model=p.folder/'pending.pth';wip_config=p.folder/'pending.json'
    torch.save(dict(architecture=a.model,model_state_dict=model.state_dict(),class_names=ds.classes,
                    input_channels=1,image_size=[224,224],mean=[.5],std=[.5],
                    best_epoch=best_epoch,validation_accuracy=best_acc/100),wip_model)
    config=dict(architecture=a.model,model_file=model_file.name,class_names=ds.classes,
                class_to_idx=ds.class_to_idx,
                preprocessing=dict(mode='grayscale',resize=[224,224],mean=[.5],std=[.5]),
                split='stratified 80/20, random_state=42',
                training=('Classroom CNN trained from scratch with Adam' if a.model=='cnn' else
                          f'{a.model.upper()} ImageNet frozen backbone feature extraction; head trained with Adam'),
                optimizer='Adam',learning_rate=a.learning_rate,epochs_requested=a.epochs,
                early_stopping_patience=a.patience,best_epoch=best_epoch,
                total_parameters=total_params,trainable_parameters=trainable_params,
                validation_accuracy=metrics['accuracy'],metrics=metrics,history=history,
                job_id=a.job_id)
    wip_config.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    p.check()
    if model_file.exists() or config_file.exists():
        backup=out/'backups'/f'{a.model}_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{a.job_id[:6]}'
        backup.mkdir(parents=True,exist_ok=True)
        if model_file.exists():shutil.copy2(model_file,backup/model_file.name)
        if config_file.exists():shutil.copy2(config_file,backup/config_file.name)
        print('Backed up previous checkpoint:',backup,flush=True)
    os.replace(wip_model,model_file);os.replace(wip_config,config_file)
    p.update(status='completed',stage='训练完成',progress=1.,epoch=len(history),
             finished_at=stamp(),message=f'最佳验证准确率 {best_acc:.2f}% · 已保存模型',
             metrics=metrics,output_model=str(model_file),output_config=str(config_file))
    print('SUCCESS - Saved model:',model_file,flush=True)
    print('SUCCESS - Saved config:',config_file,flush=True)
    print('Validation accuracy is not an independent held-out test accuracy.',flush=True)


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--job-id',required=True);a.add_argument('--model',required=True,choices=['cnn','vgg19','resnet18'])
    a.add_argument('--epochs',type=int,default=30);a.add_argument('--patience',type=int,default=10)
    a.add_argument('--batch-size',type=int,default=32);a.add_argument('--threads',type=int,default=4)
    a.add_argument('--learning-rate',type=float,default=.001)
    a.add_argument('--data-dir',type=Path,default=ROOT/'NEU-CLS')
    args=a.parse_args()
    if len(args.job_id)!=32 or any(c not in '0123456789abcdef' for c in args.job_id):a.error('Invalid job-id')
    if not (1<=args.epochs<=100 and 1<=args.patience<=50 and 1<=args.batch_size<=64 and
            1<=args.threads<=16 and 1e-6<=args.learning_rate<=.1):a.error('Invalid training parameters')
    p=Progress(args)
    try:train(p)
    except Stopped as e:
        p.update(status='stopped',stage='已停止',message=str(e),finished_at=stamp())
        print('STOPPED:',e,flush=True)
    except Exception as e:
        p.update(status='failed',stage='失败',message=f'{type(e).__name__}: {e}',finished_at=stamp())
        traceback.print_exc();sys.exit(1)
if __name__=='__main__':main()
