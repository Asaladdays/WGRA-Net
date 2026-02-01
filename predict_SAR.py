from ultralytics.models import RTDETR
import matplotlib
matplotlib.use('Agg')

data_yaml_path= '/home/zzw/ultralytics/datasets/sar.yaml'


if __name__ == '__main__':
    model = RTDETR(model='runs/detect/421_train/weights/best.pt')
    model.val(data=data_yaml_path, split='test', batch=32, device='4', imgsz=640, workers=8, save_json = True, name='321_test') #测试
    #model.val(data=data_yaml_path, batch=32, device='2', imgsz=640, workers=8)             #验证