# ISGLNet: Infrared Small Target Detection with Intrinsic Sensitivity and Guided Learning
## Performance
| **Dataset** | **IoU** | **nIoU** | **F1** | **Pd** | **Fa** |
|:-----------:|:-------:|:--------:|:------:|:------:|:------:|
|    SIRST    |  80.77  |  78.65   | 89.36  |  100.00  | 1.42  |
| NUDT-SIRST  |  93.70  |  93.36   | 96.75  |  99.17   | 1.89  |
|  IRSTD-1k   |  74.03  |  69.17   | 85.05  |  73.74   | 8.81  |

## Model Weights
| **Dataset** | **Weight** |
|:-----------:|:-------:|
|    SIRST    |  [SIRST_mIoU[80.77]_nIoU[78.65].pth.tar](https://pan.baidu.com/s/1PfSBjmohm5SQHoyKhwEx2A?pwd=dab2)  |
| NUDT-SIRST  |  [NUDT-SIRST_mIoU[93.70]_nIoU[93.36].pth.tar](https://pan.baidu.com/s/1PfSBjmohm5SQHoyKhwEx2A?pwd=dab2)  |
|  IRSTD-1k   |  [IRSTD-1k_mIoU[74.03]_nIoU[69.17].pth.tar](https://pan.baidu.com/s/1PfSBjmohm5SQHoyKhwEx2A?pwd=dab2)  |
 
## Installation
```angular2html
pip install -U openmim
mim install mmcv-full==1.7.0
mim install mmdet==2.25.0
mim install mmsegmentation==0.28.0
```
You may also need to install other packages, if you encounter a package missing error, you just need to install it using the pip command.
## Dataset Preparation
### File Structure
```angular2html
|- datasets
   |- SIRST
      |-trainval
        |-images
          |-Misc_1.png
          ......
        |-masks
          |-Misc_1.png
          ......
      |-test
        |-images
          |-Misc_50.png
          ......
        |-masks
          |-Misc_50.png
          ......
   |-NUDT-SIRST
   |-IRSTD1k
   |......
   

```
Please make sure that the path of your data set is consistent with the `data_root` in `configs/_base_/datasets/dataset_name.py`


## Training

```
python train.py <CONFIG_FILE>
```

For example:

```
python train.py configs/network/nudt.py
```

### Notes
* Be sure to set args.local_rank to 0 if using Multi-GPU training.

## Test

```
python test.py <CONFIG_FILE> <SEG_CHECKPOINT_FILE>
```

For example:

```
python test.py configs/network/nuaa.py work_dirs/nudt/20250219_203221/best.pth.tar
```

If you want to visualize the result, you only add ```--show``` at the end of the above command.

The default image save path is under <SEG_CHECKPOINT_FILE>. You can use `--work-dir` to specify the test log path, and the image save path is under this path by default. Of course, you can also use `--show-dir` to specify the image save path.


