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
rm -rf /root/.cache/torch_extensions/py38_cu111
/defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/tools/dist_test.sh "/defaultShare/newnfs/ruihao.wang/models/flashocc/240909/flashocc-stbase-4d-stereo-512x1408_4x4_1e-2_rhwang_0909.py" \
"/defaultShare/newnfs/ruihao.wang/models/flashocc/240909/epoch_24_ema.pth" 4 --eval mAP 
