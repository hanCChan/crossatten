"""Paper Eq3-5 corrected Cai model; complex convolutions and both losses retained.

Teacher feature width256 follows teacherNet.py. Paper p2398 requires equal F1/F2
and MSE(F_teacher,F1), hence corrected student F width512. No target tuning.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ComplexConv(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.conv_re=nn.Conv1d(cin,cout,3,padding=1)
        self.conv_im=nn.Conv1d(cin,cout,3,padding=1)

    def forward(self,x):
        real,imag=x.chunk(2,dim=1)
        return torch.cat((self.conv_re(real)-self.conv_im(imag),self.conv_re(imag)+self.conv_im(real)),dim=1)


class Teacher(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.conv1=nn.Conv1d(1,32,3,padding=1)
        self.batchnorm1=nn.BatchNorm1d(32)
        self.conv2=nn.Conv1d(32,64,3,padding=1)
        self.batchnorm2=nn.BatchNorm1d(64)
        self.conv3=nn.Conv1d(64,128,3,padding=1)
        self.batchnorm3=nn.BatchNorm1d(128)
        self.maxpool=nn.MaxPool1d(2)
        self.relu=nn.ReLU(inplace=True)
        self.fc1=nn.Linear(4096,512)
        self.fc2=nn.LazyLinear(256)
        self.fc3=nn.LazyLinear(128)
        self.fc4=nn.LazyLinear(classes)

    def forward(self,x):
        for conv,bn in ((self.conv1,self.batchnorm1),(self.conv2,self.batchnorm2),(self.conv3,self.batchnorm3)):
            x=self.maxpool(bn(F.leaky_relu(conv(x),.01)))
        x=self.relu(self.fc1(x.reshape(len(x),-1)))
        feature=self.relu(self.fc2(x))
        return feature,self.fc4(self.relu(self.fc3(feature)))


class Student(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.conv1=ComplexConv(1,32)
        self.batchnorm1=nn.BatchNorm1d(64)
        self.conv2=ComplexConv(32,64)
        self.batchnorm2=nn.BatchNorm1d(128)
        self.conv3=ComplexConv(64,128)
        self.batchnorm3=nn.BatchNorm1d(256)
        # Retain the upstream registered but unused layer; report inactive parameters.
        self.conv4=ComplexConv(128,256)
        self.maxpool=nn.MaxPool1d(2)
        self.relu=nn.ReLU(inplace=True)
        self.fc1=nn.Linear(8192,512)
        self.fc2=nn.LazyLinear(512)
        self.fc3=nn.LazyLinear(128)
        self.fc4=nn.LazyLinear(classes)

    def forward(self,x):
        for conv,bn in ((self.conv1,self.batchnorm1),(self.conv2,self.batchnorm2),(self.conv3,self.batchnorm3)):
            x=self.maxpool(bn(F.leaky_relu(conv(x),.01)))
        x=self.relu(self.fc1(x.reshape(len(x),-1)))
        feature=self.relu(self.fc2(x))
        return feature,self.fc4(self.relu(self.fc3(feature)))


def phase(x):
    return torch.angle(torch.fft.fft(torch.complex(x[:,0],x[:,1]),dim=-1)).unsqueeze(1)


def coral(x,y):
    mx,my=x.mean(0,keepdim=True),y.mean(0,keepdim=True)
    cx,cy=x-mx,y-my
    vx=cx.T@cx/(len(x)-1)
    vy=cy.T@cy/(len(y)-1)
    return (mx-my).square().mean()+(vx-vy).square().mean()


def all_receiver_coral(features,domains,per_receiver):
    """Exactly the average of official pairwise mean+unbiased-covariance losses."""
    if domains<2 or per_receiver<2 or len(features)!=domains*per_receiver:
        raise ValueError('CORAL needs registered balanced source-receiver blocks')
    values=features.reshape(domains,per_receiver,-1)
    means=values.mean(1)
    centered=values-means[:,None]
    covariance=centered.transpose(1,2)@centered/(per_receiver-1)
    return 2*means.var(0,unbiased=True).mean()+2*covariance.var(0,unbiased=True).mean()


def objective(features,logits,teacher_features,labels,domains,per_receiver,lam=.05,beta=.01):
    if features.shape[1]!=512 or teacher_features.shape[1]!=256:
        raise ValueError('Paper requires equal feature halves and matched teacher/F1 width')
    ce=F.cross_entropy(logits,labels)
    kd=F.mse_loss(features[:,:256],teacher_features)
    alignment=all_receiver_coral(features[:,256:],domains,per_receiver)
    # Literal paper Eq5; upstream scalar normalization is disclosed as a difference.
    return ce+lam*kd+beta*alignment,(ce,kd,alignment)


def materialize(model,teacher=False,device='cpu'):
    model.to(device).eval()
    with torch.no_grad():
        model(torch.zeros(2,1 if teacher else 2,256,device=device))
    return model
