# coding:utf-8
from ultralytics.models import RTDETR

data_yaml_path= '/home/zzw/ultralytics/datasets/sar.yaml'

if __name__ == '__main__':
    model = RTDETR(model="ultralytics/cfg/models/rt-detr/rtdetr-l4.yaml")
    model.train(data=data_yaml_path, epochs=100, batch=16, device='2', imgsz=640, workers=4, name='421_train')
