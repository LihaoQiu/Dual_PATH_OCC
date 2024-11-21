#!/bin/bash
export PATH=/root/anaconda3/condabin:$PATH
export PATH=/root/anaconda3/bin/:$PATH
export PATH=/root/anaconda3:$PATH
echo $PATH

active_env=$CONDA_DEFAULT_ENV
if [ "$active_env" = "base" ]; then
    # deal with conda
    eval "$(conda shell.bash hook)"
    conda deactivate
    echo "----- [base] deactivated -----"
fi

if [ "$active_env" != "FlashOcc" ]; then
    # deal with conda
    eval "$(conda shell.bash hook)"
    conda activate FlashOcc
    echo "----- [FlashOcc] activated -----"
fi

if [ "$active_env" = "FlashOcc" ]; then
    echo "----- [FlashOcc] activated -----"
fi

task_time="`date +%Y%m%d-%H-%M-%S`"
default_task_date="`date +%Y%m%d`"
#####pre_process -> move -> name
echo "- - - - - Start to run scheduled task [${task_time}] - - - - -"


# PYTHONPATH=/root/anaconda3/envs/FlashOcc/bin/python
# rm -rf /root/.cache/torch_extensions/py38_cu111
CUDA_VISIBLE_DEVICES=0,1,2 python -m torch.distributed.launch --nproc_per_node=3 --master_port=25644 /defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/tools/train.py \
"/defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/projects/configs/flashocc/flashocc-stbase-4d-stereo-512x1408_4x4_1e-2_rhwang_0909.py" \
--seed 0 \
--launcher pytorch





