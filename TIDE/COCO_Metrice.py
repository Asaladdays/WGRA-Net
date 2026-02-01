import warnings
import os
warnings.filterwarnings('ignore')
import argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tidecv import TIDE, datasets
import json

import matplotlib
matplotlib.use('Agg')
from pycocotools.coco import COCO


def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--anno_json', type=str, default='/home/zzw/ultralytics/TIDE/test.json', help='label coco json path')
    parser.add_argument('--pred_json', type=str, default='/home/zzw/ultralytics/runs/detect/321_test/predictions.json', help='pred coco json path')

    return parser.parse_known_args()[0]



if __name__ == '__main__':
    opt = parse_opt()
    anno_json = opt.anno_json
    pred_json = opt.pred_json

    anno = COCO(anno_json)  # init annotations api
    pred = anno.loadRes(pred_json)  # init predictions api

    # print("实际覆盖的 imgae IDs 数量", len(anno.getImgIds()))
    # print("实际文件类别:", anno.loadCats(anno.getCatIds()))
    #
    # print("标注覆盖的 imgae IDs 数量", len(pred.getImgIds()))
    # print("预测文件类别:", pred.loadCats(pred.getCatIds()))
    #
    # print("覆盖比例:", len(set(pred.getImgIds())) / len(anno.getImgIds()))
    #
    # missing_ids = set(anno.getImgIds()) - set(pred.getImgIds())
    # print("标注文件Image IDs:", anno.getImgIds()[:20])  # 输出示例：[1, 2, 3, 4, 5]
    # print("预测文件Image IDs:", pred.getImgIds()[:20])  # 输出示例：["1", "2", "3", "4", "5"]

    eval = COCOeval(anno, pred, 'bbox')
    eval.evaluate()
    eval.accumulate()
    eval.summarize()

    tide = TIDE()
    tide.evaluate_range(datasets.COCO(anno_json), datasets.COCOResult(pred_json), mode=TIDE.BOX)
    tide.summarize()
    tide.plot(out_dir='result')
    os.rename('result/predictions_bbox_summary.png', 'result/321_test.png')
